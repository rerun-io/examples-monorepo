"""The clean plate of a fixed camera: what was seen without the person, its shadow, and filling the hole with real pixels."""

import pytest
import torch
from jaxtyping import Bool, Float, UInt8
from torch import Tensor

from h3_edit import plate as module
from h3_edit.plate import Plate, clean_plate, fill_from_plate, is_fixed, shadow_of


@pytest.fixture
def room() -> UInt8[Tensor, "3 h w"]:
    """A smooth coloured room with some detail."""
    noise: Float[Tensor, "1 3 h w"] = torch.rand(1, 3, 12, 16, generator=torch.Generator().manual_seed(0)) * 90 + 90
    return torch.nn.functional.interpolate(noise, (96, 128), mode="bilinear")[0].byte()


def walk(room: UInt8[Tensor, "3 h w"], frames: int = 30, step: int = 3) -> tuple[UInt8[Tensor, "n 3 h w"], Bool[Tensor, "n h w"], Bool[Tensor, "n h w"]]:
    """A red person who walks to the right, with a shadow (60 %) at the feet: frames, person, shadow."""
    video: UInt8[Tensor, "n 3 h w"] = room[None].repeat(frames, 1, 1, 1)
    person: Bool[Tensor, "n h w"] = torch.zeros(frames, 96, 128, dtype=torch.bool)
    shadow: Bool[Tensor, "n h w"] = torch.zeros_like(person)
    for index in range(frames):
        left: int = 4 + step * index
        person[index, 20:70, left : left + 14] = True
        shadow[index, 70:80, left : left + 30] = True
    video = torch.where(shadow[:, None], (video.float() * 0.6).byte(), video)
    return torch.where(person[:, None], torch.tensor([220, 20, 20], dtype=torch.uint8)[:, None, None], video), person, shadow


def test_the_plate_is_the_room_where_it_was_seen(room: UInt8[Tensor, "3 h w"]) -> None:
    video, person, _ = walk(room)
    plate: Plate = clean_plate(video, person, margin=2)
    assert plate.seen.all()
    assert (plate.picture.float() - room.float()).abs().max() <= 2


def test_the_plate_holds_no_shadow(room: UInt8[Tensor, "3 h w"]) -> None:
    """The person stands in one place for most of the clip, and the shadow with them; the few lit frames count."""
    video, person, shadow = walk(room)
    video = torch.cat([video[5:6].repeat(40, 1, 1, 1), video])
    person = torch.cat([person[5:6].repeat(40, 1, 1), person])
    plate: Plate = clean_plate(video, person, margin=2)
    core: Bool[Tensor, "h w"] = shadow[5] & plate.seen
    core[:, 40:] = False
    assert core.any() and (plate.picture.float() - room.float()).abs().amax(dim=0)[core].max() <= 3


def test_no_outline_where_the_frames_change() -> None:
    """A soft shadow that is too weak to be found, on a flat floor: the plain median jumps where the set of frames changes."""
    floor: Float[Tensor, "h w"] = torch.full((96, 128), 150.0)
    frames: list[Tensor] = []
    people: list[Tensor] = []
    for index in range(24):
        person: Bool[Tensor, "h w"] = torch.zeros(96, 128, dtype=torch.bool)
        person[20:70, 10 + 3 * index : 30 + 3 * index] = True
        distance: Tensor = (torch.arange(128) - (20 + 3 * index)).abs().float()
        light: Tensor = 1 - 0.035 * (1 - distance / 45).clamp(0, 1)
        frames.append((floor * light).round().byte()[None].expand(3, -1, -1))
        people.append(person)
    plate: Plate = clean_plate(torch.stack(frames), torch.stack(people), margin=2)
    picture: Float[Tensor, "h w"] = plate.picture[0].float()
    assert (picture[:, 1:] - picture[:, :-1]).abs().max() <= 1 and (picture[1:] - picture[:-1]).abs().max() <= 1
    assert (picture - 150).abs().max() <= 6


def test_a_person_who_stands_still_hides_the_room(room: UInt8[Tensor, "3 h w"]) -> None:
    video, person, _ = walk(room, step=0)
    plate: Plate = clean_plate(video, person, margin=2)
    assert not plate.seen[person[0]].any()
    assert plate.seen[:, 60:].all()


def test_the_shadow_is_darker_with_the_same_colour(room: UInt8[Tensor, "3 h w"]) -> None:
    video, person, shadow = walk(room)
    video[10, :, 40:50, 54:64] = torch.tensor([20, 20, 200], dtype=torch.uint8)[:, None, None]  # near, darker in part, another colour
    plate: Plate = clean_plate(video, person, margin=2)
    alpha: Float[Tensor, "n h w"] = shadow_of(video, plate, person)
    assert alpha.shape == person.shape and alpha.min() >= 0 and alpha.max() <= 1
    assert alpha[10][72:78, 36:60].min() > 0.9  # inside the shadow
    assert alpha[10][:, 100:].max() == 0  # far from it
    assert alpha[10][10:15].max() < 0.05  # the lit wall above
    assert alpha[10][42:48, 56:62].max() < 0.05  # the blue thing
    assert ((alpha[10] > 0.05) & (alpha[10] < 0.95)).any()  # a soft edge


def test_a_deep_shadow_changes_its_colour_a_little(room: UInt8[Tensor, "3 h w"]) -> None:
    """Measured at the feet in a kitchen: 0.65, 0.64, 0.53 of the lit floor; a warm dark thing is no shadow."""
    video, person, shadow = walk(room)
    plate: Plate = clean_plate(video, person, margin=2)
    for light, expected in (((0.65, 0.64, 0.53), 1.0), ((0.95, 0.5, 0.2), 0.0)):
        shaded: Tensor = (room.float() * torch.tensor(light)[:, None, None]).byte()
        frame: Tensor = torch.where(shadow[10], shaded, room)
        alpha: Tensor = shadow_of(frame[None], plate, person[10:11])[0]
        assert alpha[73:77, 40:58].mean() == pytest.approx(expected, abs=0.03)


def test_a_weak_shadow_goes_too() -> None:
    """On a bright, smooth floor an eye sees a shadow of 5 %."""
    floor: UInt8[Tensor, "3 h w"] = torch.full((3, 96, 128), 210, dtype=torch.uint8)
    video, person, shadow = walk(floor)
    plate: Plate = clean_plate(video, person, margin=2)
    frame: Tensor = torch.where(shadow[10], (floor * 0.95).byte(), floor)
    assert shadow_of(frame[None], plate, person[10:11])[0][73:77, 40:58].min() > 0.9


def test_the_narrow_shadow_between_two_feet(room: UInt8[Tensor, "3 h w"]) -> None:
    person: Bool[Tensor, "1 h w"] = torch.zeros(1, 96, 128, dtype=torch.bool)
    person[0, 30:60, 40:52] = person[0, 30:60, 55:67] = True
    frame: Tensor = room.clone()
    frame[:, 40:60, 52:55] = (frame[:, 40:60, 52:55].float() * 0.6).byte()
    plate: Plate = Plate(room, torch.ones(96, 128, dtype=torch.bool))
    assert shadow_of(frame[None], plate, person)[0, 44:56, 52:55].min() > 0.7


def test_the_shadow_of_a_person_who_stays(room: UInt8[Tensor, "3 h w"], monkeypatch: pytest.MonkeyPatch) -> None:
    """Each shadow belongs to the nearest person: the one who stays keeps it, byte for byte."""
    monkeypatch.setattr(module, "REACH", 0.4)
    video, person, _ = walk(room)
    keep: Bool[Tensor, "n h w"] = torch.zeros_like(person)
    keep[:, 20:70, 84:96] = True
    video[:, :, 20:70, 84:96] = 40
    video[:, :, 70:78, 80:104] = (video[:, :, 70:78, 80:104].float() * 0.6).byte()
    plate: Plate = Plate(room, torch.ones(96, 128, dtype=torch.bool))
    filled, _ = fill_from_plate(video[8:10], person[8:10], plate, keep=keep[8:10])
    assert torch.equal(filled[:, :, 66:82, 80:104], video[8:10, :, 66:82, 80:104])
    assert (filled[:, :, 72:78, 30:56].float() - room[:, 72:78, 30:56].float()).abs().max() <= 5


def test_a_large_picture_gives_the_same_shadow(room: UInt8[Tensor, "3 h w"], monkeypatch: pytest.MonkeyPatch) -> None:
    video, person, _ = walk(room)
    plate: Plate = clean_plate(video, person, margin=2)
    whole: Float[Tensor, "n h w"] = shadow_of(video[8:12], plate, person[8:12])
    monkeypatch.setattr(module, "SHADOW_WIDTH", 96)
    small: Float[Tensor, "n h w"] = shadow_of(video[8:12], plate, person[8:12])
    assert small.shape == whole.shape and (small - whole).abs().mean() < 0.03


def test_another_light_is_no_shadow(room: UInt8[Tensor, "3 h w"]) -> None:
    """The camera changes its exposure: every pixel is darker, and nothing is a shadow."""
    video, person, _ = walk(room)
    plate: Plate = clean_plate(video, person, margin=2)
    darker: UInt8[Tensor, "n 3 h w"] = (room[None].float() * 0.85).byte().expand(3, -1, -1, -1)
    assert shadow_of(darker, plate, person[:3]).max() < 0.05


def test_real_pixels_fill_the_hole(room: UInt8[Tensor, "3 h w"]) -> None:
    video, person, _ = walk(room)
    plate: Plate = clean_plate(video, person, margin=2)
    filled, left = fill_from_plate(video, person, plate)
    assert not left.any()  # nothing remains to be drawn
    error: Float[Tensor, "n 3 h w"] = (filled.float() - room.float()).abs()
    assert error.max() <= 4  # person and shadow are gone
    far: Bool[Tensor, "n h w"] = torch.zeros_like(person)
    far[0, :, 110:] = True
    assert torch.equal(filled[0][:, far[0]], video[0][:, far[0]])  # untouched bytes


def test_what_was_never_seen_is_left_for_h3(room: UInt8[Tensor, "3 h w"]) -> None:
    video, person, _ = walk(room, step=0)
    filled, left = fill_from_plate(video, person, clean_plate(video, person, margin=2))
    assert left[person].all() and not left[:, :, 60:].any()
    assert torch.equal(filled[0][:, person[0]], video[0][:, person[0]])


def test_a_moving_camera_is_noticed(room: UInt8[Tensor, "3 h w"]) -> None:
    video, person, _ = walk(room)
    assert is_fixed(video, person)
    moving: UInt8[Tensor, "n 3 h w"] = torch.stack([torch.roll(frame, index // 2, dims=2) for index, frame in enumerate(video)])
    assert not is_fixed(moving, person)


@pytest.mark.parametrize("speed", [1, 4, 12])
def test_a_camera_that_pans_over_a_detailed_scene_is_not_fixed(speed: int) -> None:
    """The median of such a clip is a blur, and no small shift makes a blur fit better."""
    scene: UInt8[Tensor, "3 h wide"] = (torch.rand(3, 96, 900, generator=torch.Generator().manual_seed(0)) * 120 + 60).byte()
    scene = torch.nn.functional.avg_pool2d(scene[None].float(), 3, 1, 1)[0].byte()
    video: UInt8[Tensor, "n 3 h w"] = torch.stack([scene[:, :, speed * index : speed * index + 128] for index in range(60)])
    assert not is_fixed(video, torch.zeros(60, 96, 128, dtype=torch.bool))


def test_a_fixed_camera_may_be_noisy_and_change_its_exposure(room: UInt8[Tensor, "3 h w"]) -> None:
    draw: torch.Generator = torch.Generator().manual_seed(0)
    scene: Float[Tensor, "3 h w"] = room.float() + 40 * (torch.nn.functional.avg_pool2d(torch.rand(1, 3, 96, 128, generator=draw), 3, 1, 1)[0] - 0.5)
    frames: list[Tensor] = [scene * (0.8 + 0.01 * index) + 2 * torch.randn(3, 96, 128, generator=draw) for index in range(30)]
    assert is_fixed(torch.stack(frames).clamp(0, 255).byte(), torch.zeros(30, 96, 128, dtype=torch.bool))


def test_a_person_to_keep_is_not_touched(room: UInt8[Tensor, "3 h w"]) -> None:
    video, person, _ = walk(room)
    keep: Bool[Tensor, "n h w"] = torch.zeros_like(person)
    keep[:, 20:70, 60:75] = True
    filled, left = fill_from_plate(video, person & ~keep, clean_plate(video, person, margin=2), keep=keep)
    unchanged: Bool[Tensor, "n 3 h w"] = keep[:, None].expand_as(video)
    assert torch.equal(filled[unchanged], video[unchanged]) and not (left & keep).any()


def test_a_speck_needs_no_model(room: UInt8[Tensor, "3 h w"]) -> None:
    """A place that was never seen: a small one is closed from its surroundings, a large one stays for H3."""
    video: UInt8[Tensor, "n 3 h w"] = room[None].repeat(8, 1, 1, 1)
    person: Bool[Tensor, "n h w"] = torch.zeros(8, 96, 128, dtype=torch.bool)
    person[:, 12:14, 12:14] = True
    person[:, 40:90, 40:90] = True
    video = torch.where(person[:, None], 0, video)
    filled, left = fill_from_plate(video, person, clean_plate(video, person, margin=1), shadows=False)
    assert (filled[0].float() - room.float()).abs()[:, 12:14, 12:14].max() < 25
    assert not left[:, :30].any() and left[:, 41:89, 41:89].all()
