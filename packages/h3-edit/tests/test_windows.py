"""Long videos in windows."""

import pytest

from h3_edit.windows import Window, plan_windows, window_frames


def test_the_references_plan() -> None:
    """634 frames in windows of 73 that move by 34, as in the reference tool."""
    windows: list[Window] = plan_windows(634, window=73, stride=34)
    assert [w.start for w in windows][:3] == [0, 34, 68] and windows[-1].start == 561
    assert windows[0].first_new_token == 0 and windows[1].first_new_token == 12  # 39 frames overlap
    assert windows[1].start_token == 10


def test_as_few_windows_as_possible() -> None:
    """Every window makes the border a little darker and harsher, so there should be few; each still sees 22 frames of the last."""
    assert [w.start for w in plan_windows(362, window=107)] == [0, 85, 170, 255]
    assert [w.start for w in plan_windows(90, window=56)] == [0, 34]


@pytest.mark.parametrize("frames", [22, 73, 90, 107, 124, 362, 634])
@pytest.mark.parametrize(("window", "stride"), [(73, 34), (107, 34), (107, 85), (56, 34), (56, None), (90, None)])
def test_every_token_is_drawn_once_and_in_order(frames: int, window: int, stride: int | None) -> None:
    drawn: list[int] = []
    for part in plan_windows(frames, window, stride):
        assert part.start % 17 == 0 and part.start + part.frames <= frames
        assert part.first_new_token == 0 or part.first_new_token >= 2  # a later window always sees the one before it
        drawn += range(part.start_token + part.first_new_token, part.start_token + part.tokens)
    assert drawn == list(range((frames - 5) // 17 * 5 + 2))


def test_larger_pictures_get_shorter_windows() -> None:
    assert window_frames(82 * 44) == 90  # 1312x704
    assert window_frames(82 * 32) == 107
    assert window_frames(80 * 60) == 73  # the reference's own example, 1280x960
    with pytest.raises(ValueError, match="too large"):
        window_frames(120 * 68)
