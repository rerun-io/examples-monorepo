"""The scorer on pictures with known scores, and on a synthetic scene whose cameras and people are known."""

import dataclasses
import functools
import math
import shutil
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from scene_files import SEGMENT, write_benchmark, write_scene_folder
from serde.json import from_json
from synthetic_models import write_models
from synthetic_scene import synthetic_scene

pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (open4dgs envs)")

INPUTS: tuple[str, ...] = tuple(f"rig_{rig:02d}/cam_00" for rig in range(4))
HELD_OUT: tuple[str, ...] = ("rig_04/cam_00", "rig_05/cam_00")
SIZE: tuple[int, int] = (192, 144)
FRAMES: int = 4


def moving_picture(frames: int = 3) -> torch.Tensor:
    """A smooth random picture that moves 2 px to the right per frame, uint8 ``[t, h, w, 3]``."""
    coarse = torch.rand(1, 3, 12, 20, generator=torch.Generator().manual_seed(0))
    wide = torch.nn.functional.interpolate(coarse, size=(96, 160), mode="bicubic").clamp(0, 1)[0].permute(1, 2, 0)
    return torch.stack([(wide[:, 20 - 2 * f : 148 - 2 * f] * 255).round().to(torch.uint8) for f in range(frames)])


@pytest.fixture
def random_lpips(monkeypatch: pytest.MonkeyPatch) -> None:
    """LPIPS with random weights: no download; zero for equal pictures, otherwise a number without a meaning."""
    import torchmetrics.image.lpip as lpip_module

    monkeypatch.setattr(lpip_module, "_NoTrainLpips", functools.partial(lpip_module._NoTrainLpips, pretrained=False, pnet_rand=True))


def score_known(
    truth: torch.Tensor, picture: Callable[[int], torch.Tensor], valid: torch.Tensor | None = None, area: tuple[int, int, int, int] = (0, 0, 128, 96)
) -> dict:
    from open4dgs.evaluate import Metrics

    from studiorecon.score import score_pictures

    flow = torch.zeros(len(truth) - 1, *truth.shape[1:3], 2)
    flow[..., 0] = -2.0  # a pixel was 2 px further left in the frame before
    return score_pictures(
        Metrics(torch.device("cpu")),
        lambda frame: picture(frame)[None],
        truth,
        torch.ones(truth.shape[1:3], dtype=torch.bool) if valid is None else valid,
        [None, (40, 20, 100, 80), (40, 20, 100, 80)],
        flow,
        area,
    )


@pytest.mark.usefixtures("random_lpips")
def test_a_perfect_picture() -> None:
    truth = moving_picture()
    for scores in score_known(truth, lambda f: truth[f].float() / 255.0).values():
        assert scores.psnr[0] == math.inf
        assert scores.ssim[0] == pytest.approx(1.0, abs=1e-5)
        assert scores.lpips[0] == pytest.approx(0.0, abs=1e-6)
        assert scores.warp_l2[0] < 0.01  # the picture moves exactly as the flow says


@pytest.mark.usefixtures("random_lpips")
def test_an_error_outside_the_people_box_counts_for_the_full_frame_only() -> None:
    truth = moving_picture()

    def picture(frame: int) -> torch.Tensor:
        out = truth[frame].float() / 255.0
        out[:, 100:] = 1.0 - out[:, 100:]
        return out

    scores = score_known(truth, picture)
    assert scores["people"].psnr[0] == math.inf and scores["full"].psnr[0] < 20.0


@pytest.mark.usefixtures("random_lpips")
def test_a_narrower_field_of_view_leaves_the_border_out() -> None:
    truth = moving_picture()

    def picture(frame: int) -> torch.Tensor:
        out = truth[frame].float() / 255.0
        out[:, 90:] = 1.0 - out[:, 90:]  # the people's box ends at 100
        return out

    for scores in score_known(truth, picture, area=(10, 10, 90, 86)).values():
        assert scores.psnr[0] == math.inf and scores.warp_l2[0] < 0.01
    for scores in score_known(truth, picture, area=(10, 10, 92, 86)).values():
        assert scores.psnr[0] < 30.0
    assert set(score_known(truth, picture, area=(0, 0, 60, 96))) == {"full"}  # 20 px of the people's box are left


@pytest.mark.usefixtures("random_lpips")
def test_a_shifted_picture_loses_psnr_but_moves_as_steadily() -> None:
    truth = moving_picture()
    shifted = score_known(truth, lambda f: truth[f].roll(4, dims=1).float() / 255.0)["people"]
    # The reference, by hand: the mean over the two frames with a box of 10 log10(255^2 / mean square difference).
    inside = truth[1:, 20:80, 40:100].double() - truth[1:, 20:80, 36:96].double()
    assert shifted.psnr[0] == pytest.approx(float((10 * torch.log10(255.0**2 / (inside**2).mean(dim=(1, 2, 3)))).mean()), abs=1e-3)
    assert shifted.ssim[0] < 0.99 and shifted.warp_l2[0] < 0.01


@pytest.mark.usefixtures("random_lpips")
def test_a_flat_picture_is_steady_and_a_flickering_one_is_not() -> None:
    truth = torch.full((3, 96, 128, 3), 51, dtype=torch.uint8)  # 0.2
    flat = score_known(truth, lambda f: torch.full((96, 128, 3), 0.3))["full"]
    assert flat.psnr[0] == pytest.approx(20.0, abs=1e-3) and flat.warp_l2[0] == pytest.approx(0.0, abs=1e-6)
    flicker = score_known(truth, lambda f: torch.full((96, 128, 3), 0.3 + 0.1 * (f % 2)))["full"]
    assert flicker.warp_l2[0] == pytest.approx(0.1, abs=1e-5)


@pytest.mark.usefixtures("random_lpips")
def test_pixels_that_the_source_does_not_cover_cannot_be_wrong() -> None:
    truth = moving_picture()
    valid = torch.ones(96, 128, dtype=torch.bool)
    valid[:, :10] = False
    colours = truth.float() / 255.0
    colours[:, :, :10] = 0.5
    assert score_known(truth, lambda f: colours[f], valid)["full"].psnr[0] == math.inf


def test_mask_overlap_skips_other_people_and_frames_without_true_people() -> None:
    from studiorecon.score import mask_overlap

    drawn, people, others = (torch.zeros(2, 10, 10, dtype=torch.bool) for _ in range(3))
    people[0, :, :4] = True
    drawn[:, :, 2:8] = True  # drawn in the second frame too, where the masks missed the people
    assert mask_overlap(drawn, people, others) == pytest.approx(20 / 80)
    others[0, :, 6:] = True
    assert mask_overlap(drawn, people, others) == pytest.approx(20 / 60)


def test_angles_are_horizontal_and_seen_from_the_people() -> None:
    from open4dgs.evaluate import look_at

    from studiorecon.score import angles_around

    up = torch.tensor([0.0, 0.0, 1.0])
    eyes = torch.tensor([[3.0, 1.0, 1.0], [1.0, 3.0, 2.5], [0.0, 1.0, 1.5]])
    poses = torch.stack([look_at(eye, torch.tensor([1.0, 1.0, 0.0]), up) for eye in eyes])
    angles = angles_around(poses, np.array([1.0, 1.0, 0.9]))
    np.testing.assert_allclose(angles, [[0, 90, 180], [90, 0, 90], [180, 90, 0]], atol=0.05)


def write_scene(root: Path, *, frames: int = FRAMES, noise: bool = False) -> None:
    """A source segment of six cameras (``INPUTS`` see quarter turns, ``HELD_OUT`` stand 0.3 rad further), and the scorer's folder for it.

    posekit needs a GPU, so its layer is written here from the true masks, with a bystander beside a camera and a false find of one frame. ``noise``
    puts random pixels in the held-out videos.
    """
    scene = synthetic_scene(cameras=4, frames=frames, size=SIZE, extra=(0.3, 0.3 + np.pi / 2))
    if noise:
        videos = tuple(torch.randint_like(video, 256) if camera >= 4 else video for camera, video in enumerate(scene.clip.frames))
        scene = dataclasses.replace(scene, clip=dataclasses.replace(scene.clip, frames=videos))
    for ids in scene.people.ids:
        ids[:, 40:60, :5] = 3
        ids[0, 70:90, :5] = 4
    beside = np.tile(np.float32([2.3, 0.0, 1.0]), (frames, 1))
    once = np.float32([[0.0, 0.0, 1.0], *[[np.nan] * 3] * (frames - 1)])
    write_scene_folder(root / "scorer", scene, bystanders={2: beside, 3: once})
    shutil.copy(root / "scorer" / "clip" / f"{SEGMENT}.rrd", root / "source.rrd")


def scene_at(root: Path) -> "object":
    from studiorecon.clip import Scene

    return Scene(name="synthetic", rrd=root / "source.rrd", cameras=INPUTS, frames=(0, FRAMES), window=(0, FRAMES), max_side=SIZE[0])


@pytest.mark.integration
def test_the_flow_leads_to_the_frame_before() -> None:
    """The direction that ``score_known`` writes by hand; ``score_pictures`` reads the frame before at pixel + flow."""
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    from studiorecon.score import flow_to_previous

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # RAFT needs 128 px; the picture moves 6 px to the right and 2 px down per frame, and its height is no multiple of 8.
    texture = torch.rand(1, 3, 40, 50, generator=torch.Generator().manual_seed(0))
    wide = (torch.nn.functional.interpolate(texture, size=(320, 400), mode="bicubic").clamp(0, 1)[0].permute(1, 2, 0) * 255).to(torch.uint8)
    frames = torch.stack([wide[20 - 2 * f : 230 - 2 * f, 60 - 6 * f : 316 - 6 * f] for f in range(6)])
    flow = flow_to_previous(raft_large(weights=Raft_Large_Weights.DEFAULT, progress=False).eval().to(device), frames, device)
    assert flow.shape == (5, 210, 256, 2)
    for pair in flow.cpu():
        torch.testing.assert_close(pair[16:-16, 16:-16].reshape(-1, 2).median(dim=0).values, torch.tensor([-6.0, -2.0]), atol=0.3, rtol=0.0)


@pytest.mark.integration
def test_the_baselines_of_a_scene_and_the_leak_rule(tmp_path: Path) -> None:
    """Noise in the held-out videos changes the scores, and nothing that the pipeline may read."""
    from studiorecon.clip import read_cameras
    from studiorecon.score import score_scene

    reports, clips = {}, {}
    for name in ("clean", "noise"):
        write_scene(tmp_path / name, noise=name == "noise")
        scene = scene_at(tmp_path / name)
        clips[name] = read_cameras(scene.rrd, scene.cameras, scene.frames, scene.max_side).clip
        reports[name] = score_scene(scene, HELD_OUT, tmp_path / name / "scorer", seed=0)
        assert {path.name for path in (tmp_path / name).iterdir()} == {"source.rrd", "scorer"}
    for a, b in zip(clips["clean"].frames, clips["noise"].frames, strict=True):
        assert torch.equal(a, b)

    clean, noise = reports["clean"], reports["noise"]
    assert (clean.frames, clean.size_wh) == (FRAMES, SIZE)
    assert [(s.camera, s.region, s.method) for s in clean.scores] == [
        (camera, region, method) for camera in HELD_OUT for region in ("full", "people") for method in ("nearest_camera", "mean_colour")
    ]
    assert [s.nearest_input for s in clean.scores] == [INPUTS[0]] * 4 + [INPUTS[1]] * 4  # 0.3 rad further, not 1.27 back
    # The people walk around (-0.03, 0.08), the cameras stand 2.6 m from (0, 0).
    bearings = [np.arctan2(2.6 * np.sin(a) - 0.08, 2.6 * np.cos(a) + 0.03) for a in (0.0, 0.3)]
    assert clean.scores[0].angle_deg == pytest.approx(np.degrees(bearings[1] - bearings[0]), abs=0.5)
    assert all(s.distance_m == pytest.approx(2 * 2.6 * np.sin(0.15), abs=1e-3) for s in clean.scores)
    assert all(a.psnr != b.psnr and a.warp_l2 != b.warp_l2 for a, b in zip(clean.scores, noise.scores, strict=True))
    assert all(b.psnr < a.psnr and b.lpips > a.lpips for a, b in zip(clean.scores, noise.scores, strict=True) if a.method == "nearest_camera")


@pytest.mark.integration
def test_the_authors_camera_is_scored_alone_with_the_people_that_all_cameras_find(tmp_path: Path) -> None:
    from studiorecon.apis.benchmark import BenchmarkConfig, main
    from studiorecon.contract import Report

    write_scene(tmp_path)
    folder = tmp_path / "score" / "take"
    for copy in (folder, folder / "authors_camera"):  # masks of all six cameras: other ones would be refused
        shutil.copytree(tmp_path / "scorer", copy)
    benchmark = write_benchmark(tmp_path, cameras=(0, 1, 2, 3), held_out=(4, 5), authors_camera=5, window="[0, 4]", frames="[0, 4]")
    main(BenchmarkConfig(benchmark, tmp_path, tmp_path))
    report = from_json(Report, (tmp_path / "score" / "take.json").read_text())
    assert {score.camera for score in report.scores} == set(HELD_OUT)
    assert {score.camera for score in report.authors_camera} == {HELD_OUT[1]}
    main_row = next(score for score in report.scores if score.camera == HELD_OUT[1])
    assert {(score.nearest_input, score.angle_deg) for score in report.authors_camera} == {(main_row.nearest_input, main_row.angle_deg)}


@pytest.mark.integration
@pytest.mark.parametrize(
    "other",
    [{"held_out": HELD_OUT[:1]}, {"window": (1, FRAMES)}, {"max_side": SIZE[0] // 2}],
)
def test_the_scorers_folder_of_another_scene_is_refused(tmp_path: Path, other: dict) -> None:
    from studiorecon.score import read_truth

    write_scene(tmp_path)
    held_out = other.pop("held_out", HELD_OUT)
    with pytest.raises(ValueError, match="holds a clip of"):
        read_truth(dataclasses.replace(scene_at(tmp_path), **other), held_out, tmp_path / "scorer")


@pytest.mark.usefixtures("random_lpips")
def test_an_input_camera_is_never_scored(tmp_path: Path) -> None:
    from studiorecon.score import score_scene

    write_scene(tmp_path)
    with pytest.raises(ValueError, match="rig_01.* are held out and input cameras"):
        score_scene(scene_at(tmp_path), (INPUTS[1],), tmp_path / "scorer", seed=0, field_of_view=(0.5, 0.5))


@pytest.mark.integration
def test_every_held_out_camera_has_its_own_masks_and_bystanders_do_not_count(tmp_path: Path) -> None:
    from studiorecon.score import read_truth

    write_scene(tmp_path)
    truth = read_truth(scene_at(tmp_path), HELD_OUT, tmp_path / "scorer")
    assert truth.people.people == (0, 1) and truth.held_out == 2
    assert not truth.people.mask(0, truth.people.people)[:, :, :5].any() and truth.people.mask(0)[:, 40:60, :5].all() and truth.people.mask(0)[0, 70:90, :5].all()
    held_out = synthetic_scene(cameras=4, frames=FRAMES, size=SIZE, start=0.3)
    for camera in range(2):
        torch.testing.assert_close(truth.people.mask(camera, (0, 1))[:, :, 5:], held_out.people.mask(camera)[:, :, 5:])


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="gsplat renders on CUDA only")
def test_a_model_at_the_true_surface_beats_the_baselines(tmp_path: Path) -> None:
    """The splats of the true surfaces, drawn at the held-out cameras: a wrong pose or lens would show."""
    from open4dgs.trigs_adapter import TrainConfig, untrained_clip

    from studiorecon.room import Plates, RoomConfig, lift_plates, raster_clip
    from studiorecon.score import score_scene

    write_scene(tmp_path, frames=2)
    truth = synthetic_scene(cameras=24, frames=1, size=(768, 576))
    config = RoomConfig(points_per_camera=60_000)

    def splats(seen: torch.Tensor):  # noqa: ANN202
        plates = Plates(rgb=tuple(frames[0] for frames in truth.clip.frames), seen=tuple(seen))
        cloud = lift_plates(truth.clip, plates, torch.from_numpy(truth.depth_m[:, 0]), config, seed=0)
        still = dataclasses.replace(truth.clip, frames=tuple(f.expand(2, -1, -1, -1) for f in truth.clip.frames), frame_indices=torch.arange(2))
        return untrained_clip(raster_clip(still), dataclasses.replace(cloud, frame_end=1), TrainConfig(sh_degree=0), ())

    people = torch.stack([ids[0] > 0 for ids in truth.people.ids])
    # The clean-up may know the room, but not who stands in it.
    empty = {f"rig_{4 + c:02d}/cam_00": torch.from_numpy(synthetic_scene(frames=1, size=SIZE, start=0.3).empty_rgb[c]) for c in range(2)}
    scene = dataclasses.replace(scene_at(tmp_path), frames=(0, 2), window=(0, 2))  # the splats stand still; the people walk 3 cm in between
    report = score_scene(scene, HELD_OUT, tmp_path / "scorer", seed=0, models=(splats(torch.ones_like(people)), splats(people)), clean_room=lambda name, *_: empty[name])
    by = {(s.camera, s.region, s.method): s for s in report.scores}
    for camera in HELD_OUT:
        ours = by[camera, "people", "ours"]
        assert ours.mask_iou is not None and ours.mask_iou > 0.8  # untrained splats draw 1 px too wide; the people are 25 px wide
        assert by[camera, "people", "ours_clean_room"].mask_iou == ours.mask_iou
        assert by[camera, "full", "ours_clean_room"].psnr > by[camera, "full", "ours"].psnr  # the true room, not splats of it
        for region in ("full", "people"):
            assert by[camera, region, "ours_clean_room"].psnr > by[camera, region, "nearest_camera"].psnr + 3.0
            assert by[camera, region, "ours"].psnr > by[camera, region, "nearest_camera"].psnr + 3.0


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="gsplat renders on CUDA only")
@pytest.mark.usefixtures("random_lpips")
def test_the_report_says_who_is_in_the_model_and_what_the_stages_cost(tmp_path: Path) -> None:
    from simplecv.run_record import start_run

    from studiorecon.apis.benchmark import BenchmarkConfig, main
    from studiorecon.clip import read_cameras
    from studiorecon.contract import Report

    size = (256, 192)  # RAFT needs 128 px
    scene = synthetic_scene(cameras=4, size=size, extra=(0.3,))
    inputs = synthetic_scene(cameras=4, size=size)
    write_scene_folder(tmp_path / "score" / "take", scene)
    shutil.copy(tmp_path / "score" / "take" / "clip" / f"{SEGMENT}.rrd", tmp_path / "source.rrd")
    shutil.copytree(tmp_path / "score" / "take", tmp_path / "score" / "take" / "authors_camera")
    write_scene_folder(tmp_path / "take", inputs)
    write_models(tmp_path / "take", SEGMENT, inputs)
    main(BenchmarkConfig(write_benchmark(tmp_path, cameras=(0, 1, 2, 3), held_out=(4,), authors_camera=4, max_side=256), tmp_path, tmp_path, clean_up=False))
    report = from_json(Report, (tmp_path / "score" / "take.json").read_text())
    assert report.people == (0,) and report.left_out == {1: "no start points"}  # posekit's layer says that both are to be reconstructed
    assert set(report.seconds) == {"people_masks", "room", "people_w000", "score_truth", "score"}
    assert report.commit.startswith(start_run("", source=Path(__file__)).git_commit) and report.seed == 0
    assert {score.frames for score in report.scores} == {8}
    narrow = cv2.imread(str(tmp_path / "score" / "take" / "authors_camera" / "rig_04_cam_00.jpg"))[..., ::-1]
    assert narrow.shape == (96, 256, 3)  # the middle half of the width and height of each picture
    assert np.abs(narrow[:, :128].astype(int) - scene.clip.frames[4][4, 48:144, 64:192].numpy()).mean() < 8.0
    assert {score.camera for score in report.authors_camera} == {"rig_04/cam_00"}
    # The flat colour is the same one, against the middle of the true frames only.
    flat = next(score for score in report.authors_camera if (score.method, score.region) == ("mean_colour", "full"))
    decoded = read_cameras(tmp_path / "source.rrd", (*INPUTS, "rig_04/cam_00"), (0, 8), 256).clip.frames
    colour = torch.stack([video.double().mean(dim=(1, 2)) for video in decoded[:4]]).mean(dim=0)
    middle = decoded[4][:, 48:144, 64:192].double() - colour[:, None, None]
    assert flat.psnr == pytest.approx(float((10 * torch.log10(255.0**2 / (middle**2).mean(dim=(1, 2, 3)))).mean()), abs=1e-3)
    pair = cv2.imread(str(tmp_path / "score" / "take" / "rig_04_cam_00.jpg"))[..., ::-1]
    truth = scene.clip.frames[4][4].numpy()
    assert pair.shape == (192, 512, 3)
    assert np.abs(pair[:, :256].astype(int) - truth).mean() < 8.0 and np.abs(pair[:, 256:].astype(int) - truth).mean() > 8.0
