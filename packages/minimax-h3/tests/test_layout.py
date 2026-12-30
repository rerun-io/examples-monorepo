"""Where every row sits, against numbers from ComfyUI's own packing (run once on the CPU) and diffusers' layout."""

from types import SimpleNamespace

import pytest
import torch
from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep, MiniMaxH3Ref2VAPrepareLayoutStep

from minimax_h3.layout import (
    Condition,
    Layout,
    audio_latents,
    audio_length,
    audio_tokens,
    pack,
    references,
    video_latents,
    video_length,
    video_tokens,
    whole_frames,
)

TEXT: torch.Tensor = torch.ones(50, dtype=torch.long)
HISTORY: float = -17.0


def video(tokens: int, frame: float = 0.0, height: int = 4, width: int = 6, top: int = 0, left: int = 0) -> Condition:
    return Condition(torch.zeros(24, tokens, height, width), frame=frame, top=top, left=left)


def sound(tokens: int, frame: float = 0.0) -> Condition:
    return Condition(torch.zeros(32, 2, tokens), frame=frame)


def test_frame_counts() -> None:
    assert [whole_frames(n) for n in (1, 5, 6, 22, 23, 80, 107, 357)] == [22, 22, 22, 22, 39, 90, 107, 362]
    assert [video_length(n) for n in (22, 73, 107, 124, 634)] == [7, 22, 32, 37, 187]
    assert [audio_length(n) for n in (22, 56, 73, 107, 124, 634)] == [37, 93, 122, 178, 207, 1057]
    with pytest.raises(ValueError, match="not 5"):  # the VAE decodes no clip from its two latents
        video_length(5)


def test_person_removal_with_history_has_comfys_layout() -> None:
    """History before the target, then the boundary frame and the green guide on the target's own place."""
    conditions: list[Condition] = [video(5, HISTORY), video(1), sound(28, HISTORY), sound(2), video(7)]
    layout: Layout = pack(TEXT, conditions, frames=22, height=4, width=6)
    assert len(layout.positions) == 304
    clock: list[float] = layout.positions[:, 0].tolist()
    starts: list[int] = [0, 50, 80, 86, 142, 146, 188, 262]  # text, history, boundary, their sounds, guide, sound, video
    assert [clock[row] for row in starts] == pytest.approx([0, 50, 78.3333, 50, 78.3333, 78.3333, 78.3333, 78.3333], abs=1e-4)
    assert clock[262::6] == pytest.approx([78.3333, 80, 86.6667, 93.3333, 100, 106.6667, 108.3333], abs=1e-4)
    assert clock[50:80:6] == pytest.approx([50, 51.6667, 58.3333, 65, 71.6667], abs=1e-4)
    assert layout.condition_video_rows == 13 * 6 and layout.condition_audio_rows == 60


def test_first_and_last_frame_have_diffusers_layout() -> None:
    frames, height, width = 124, 48, 84
    expected = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        TEXT, video_length(frames), height, width, audio_length(frames), (1, 2, 2), 2, 2, 0, ("first", "last")
    )
    layout: Layout = pack(TEXT, [video(1, 0.0, height, width), video(1, frames - 1.0, height, width)], frames, height, width)
    assert torch.allclose(layout.positions, expected[0], atol=1e-9)
    assert torch.equal(layout.tags, expected[1])
    assert all(torch.equal(got, want) for got, want in zip((layout.video_rows, layout.audio_rows, layout.text_rows), expected[2:5], strict=True))


@pytest.mark.parametrize("picture", [(84, 48), (96, 54)], ids=["768x1344", "864x1536"])
def test_a_picture_and_a_sound_have_diffusers_reference_layout(picture: tuple[int, int]) -> None:
    """photo-spin's request: a picture of any size, a silent sound as long as the video, and a 768x1344 video of 124 frames."""
    latents: list[torch.Tensor] = [torch.zeros(24, 1, *picture), torch.zeros(32, 2, audio_length(124))]
    expected = MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
        TEXT, [SimpleNamespace(kind="image", has_audio=False), SimpleNamespace(kind="audio", has_audio=True)],
        [latents[0][None]], [audio_tokens(latents[1])], video_length(124), 84, 48, audio_length(124), (1, 2, 2), 2, 2, 0,
    )  # fmt: skip
    layout: Layout = pack(TEXT, references(latents), frames=124, height=84, width=48)
    assert torch.equal(layout.positions.float(), expected[0].float())  # as the transformer reads them
    assert torch.equal(layout.tags, expected[1])
    assert all(torch.equal(got, want) for got, want in zip((layout.video_rows, layout.audio_rows, layout.text_rows), expected[2:5], strict=True))
    assert (layout.condition_video_rows, layout.condition_audio_rows) == expected[5:]


def test_a_part_of_the_canvas_keeps_its_place() -> None:
    """The reference's own case: a 44x78 source at row 8 of a 60x78 canvas, 22 latent frames."""
    layout: Layout = pack(TEXT[:1], [video(22, height=44, width=78, top=8)], frames=73, height=60, width=78)
    rows: torch.Tensor = layout.positions[layout.video_rows]
    assert layout.condition_video_rows == 22 * 22 * 39 == 18_876
    target: torch.Tensor = rows[18_876:].reshape(22, 30, 39, 3)
    assert torch.equal(rows[:18_876].reshape(22, 22, 39, 3), target[:, 4:26])


def test_a_condition_must_cover_whole_patches() -> None:
    with pytest.raises(ValueError, match="whole 2x2 patches"):
        pack(TEXT, [video(1, height=3)], frames=22, height=4, width=6)
    with pytest.raises(ValueError, match="outside"):
        pack(TEXT, [video(1, top=2)], frames=22, height=4, width=6)


def test_tokens_and_latents_are_the_same_numbers() -> None:
    latents: torch.Tensor = torch.randn(24, 3, 4, 6)
    tokens: torch.Tensor = video_tokens(latents)
    assert tokens.shape == (3 * 2 * 3, 96)
    assert tokens[1, :4].tolist() == latents[0, 0, 0:2, 2:4].flatten().tolist()  # the second patch, channel by channel
    assert torch.equal(video_latents(tokens, 4, 6), latents)
    audio: torch.Tensor = torch.randn(32, 2, 5)
    assert audio_tokens(audio)[5].tolist() == audio[:, 1, 0].tolist()  # the right channel follows the left one
    assert torch.equal(audio_latents(audio_tokens(audio)), audio)
