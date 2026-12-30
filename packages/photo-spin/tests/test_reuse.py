"""The shared run with stand-ins for the models: each part alone, reuse of finished parts, and files only for the parts that are on."""

import zipfile
from pathlib import Path

import numpy as np
import pytest
import rerun as rr
import torch
from PIL import Image
from rerun.chunk import RrdReader
from torch import Tensor

from photo_spin.apis import run as run_module
from photo_spin.apis.run import RunResult, SpinConfig, run
from photo_spin.matte import CutOut
from photo_spin.rerun_log import save_scene
from photo_spin.results import Made, Results, VideoKey
from photo_spin.scene import Scene
from photo_spin.spin import Models
from photo_spin.steps import Steps


def small_scene(cameras: int) -> Scene:
    """Cameras in one place with black pictures, and one point."""
    pictures = np.zeros((cameras, 16, 16, 3), dtype=np.uint8)
    poses, pinholes = (np.tile(np.eye(size), (cameras, 1, 1)) for size in (4, 3))
    ones = np.ones((cameras, 16, 16), dtype=np.float32)
    return Scene(list(range(0, 2 * cameras, 2)), poses, pinholes, pictures, ones, np.zeros((1, 3)), np.zeros((1, 3), dtype=np.uint8), "")


@pytest.fixture
def photo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A photo, and stand-ins for the three models."""

    def cut_out(_model: object, images: Tensor) -> CutOut:
        alpha: Tensor = torch.zeros(images.shape[0], *images.shape[2:], dtype=torch.uint8)
        alpha[:, 16:48, 24:40] = 255
        return CutOut(images, alpha)

    def solve_scene(_cut: CutOut) -> Scene:
        return small_scene(3)

    monkeypatch.setattr(run_module, "cut_out", cut_out)
    monkeypatch.setattr(run_module, "follow_body", lambda *_: [])
    monkeypatch.setattr(run_module, "draw", lambda *_: torch.zeros(4, 3, 64, 64, dtype=torch.uint8))
    monkeypatch.setattr(run_module, "solve_scene", solve_scene)
    monkeypatch.setattr(run_module, "free_gpu_gb", lambda: 30.0)
    monkeypatch.setattr(Models, "birefnet", None)
    monkeypatch.setattr(Models, "h3", None)
    path: Path = tmp_path / "person.png"
    Image.fromarray(np.full((64, 64, 3), 90, dtype=np.uint8)).save(path)
    return path


def test_a_video_that_goes_while_the_page_looks_for_it_is_no_error() -> None:
    class Leaving(dict[VideoKey, Made]):
        def __contains__(self, key: object) -> bool:
            found: bool = super().__contains__(key)
            if found:
                self.clear()  # a run of the same page keeps newer videos now
            return found

    key: VideoKey = VideoKey("photo", "auto", 1, cut_out=True, follow=True)
    made: Made = Made(None, Path("a.mp4"))
    assert Results(videos=Leaving({key: made})).find(key._replace(follow=False), Steps(False, False, True, False)) is made


def spin(photo: Path, results: Results, steps: Steps, seed: int = 1) -> RunResult:
    with rr.RecordingStream("test"):
        return run(SpinConfig(photo, photo.parent / "out", seed, steps=steps), Models(), results, lambda _: None)


def test_the_cut_out_alone_gives_one_picture(photo: Path) -> None:
    result: RunResult = spin(photo, Results(), Steps(True, False, False, False))
    assert result.ran == ["cut_out"]
    assert [path.name for path in result.files] == ["person-cut-out.png"]
    assert np.asarray(Image.open(result.files[0])).shape == (64, 64, 4)


def test_3d_after_the_video_runs_only_3d(photo: Path) -> None:
    results: Results = Results()
    assert spin(photo, results, Steps(True, True, True, False)).ran == ["cut_out", "video", "masks"]
    assert spin(photo, results, Steps(True, True, True, True)).ran == ["scene"]
    alone: RunResult = spin(photo, results, Steps(False, False, False, True))
    assert alone.ran == []
    assert [path.name for path in alone.files] == ["person-seed1-3d.rrd"]


def test_another_seed_or_another_cut_out_setting_makes_a_new_video(photo: Path) -> None:
    results: Results = Results()
    spin(photo, results, Steps(True, True, False, False))
    assert spin(photo, results, Steps(True, True, False, False), seed=2).ran == ["video"]
    assert spin(photo, results, Steps(False, True, False, False)).ran == ["video"]


def test_3d_alone_brings_the_video_and_the_masks(photo: Path) -> None:
    assert spin(photo, Results(), Steps(False, False, False, True)).ran == ["video", "masks", "scene"]


@pytest.mark.parametrize("stage", ["Writing the frames", "Finding cameras, depth and points"])
def test_a_run_that_is_stopped_can_be_tried_again(photo: Path, stage: str) -> None:
    results: Results = Results()

    def stop(line: str) -> None:
        if line == stage:
            raise InterruptedError

    with pytest.raises(InterruptedError), rr.RecordingStream("test"):
        run(SpinConfig(photo, photo.parent / "out", 1), Models(), results, stop)
    again: RunResult = spin(photo, results, Steps())
    assert "video" not in again.ran and "scene" in again.ran
    assert len(again.files) == 5 and all(path.is_file() for path in again.files)


def test_the_zip_holds_every_frame_with_its_transparency_and_nothing_lies_beside_it(photo: Path) -> None:
    result: RunResult = spin(photo, Results(), Steps(True, True, True, False))
    with zipfile.ZipFile(result.files[-1]) as archive:
        assert archive.namelist() == ["0000.png", "0001.png", "0002.png", "0003.png"]
        frame = np.asarray(Image.open(archive.open("0003.png")))
    assert frame.shape == (64, 64, 4) and frame[32, 32, 3] == 255 and frame[0, 0, 3] == 0
    assert not [path for path in result.files[-1].parent.iterdir() if path.is_dir()]


def test_frames_that_no_step_can_need_again_leave_the_ram(photo: Path) -> None:
    results: Results = Results()
    spin(photo, results, Steps(True, True, True, False))
    (made,) = results.videos.values()
    assert made.frames is None and made.masks is not None and made.masks.cut is not None
    spin(photo, results, Steps())
    assert made.masks is not None and made.masks.cut is None
    assert spin(photo, results, Steps()).ran == []


def test_a_failed_3d_file_can_be_tried_again(photo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results: Results = Results()

    def full_disk(*_: object) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as broken:
        broken.setattr(run_module, "save_scene", full_disk)
        with pytest.raises(OSError, match="disk full"):
            spin(photo, results, Steps())
    assert spin(photo, results, Steps()).ran == ["scene"]


def test_a_picture_that_cannot_be_written_is_an_error(photo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("cv2.imencode", lambda *_: (False, None))
    with pytest.raises(OSError, match="PNG"):
        spin(photo, Results(), Steps(True, False, False, False))


def test_the_3d_file_holds_every_camera_in_few_chunks(tmp_path: Path) -> None:
    path: Path = save_scene(small_scene(40), tmp_path / "scene.rrd")
    chunks = RrdReader(path).stream().to_chunks()
    entities: set[str] = {str(chunk.entity_path) for chunk in chunks}
    assert len([entity for entity in entities if entity.startswith("/scene/cameras/")]) == 40
    assert len([chunk for chunk in chunks if str(chunk.entity_path) == "/depth"]) == 1


def test_a_body_that_does_not_fit_gives_todays_video_and_one_line(photo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    drawn: list[object] = []
    monkeypatch.setattr(run_module, "follow_body", lambda *_: "the 3D body does not fit the photo")
    monkeypatch.setattr(run_module, "draw", lambda *values: drawn.append(values[-1]) or torch.zeros(4, 3, 64, 64, dtype=torch.uint8))
    results: Results = Results()
    result: RunResult = spin(photo, results, Steps(True, True, False, False))
    assert "does not fit" in result.body_note and drawn == [[]]
    assert "may zoom or turn unevenly" in result.body_note and "\n" not in result.body_note
    assert spin(photo, results, Steps(True, True, False, False)).body_note == result.body_note
    monkeypatch.setattr(run_module, "free_gpu_gb", lambda: 20.0)  # enough for a video without a body, and we know that there is none
    assert spin(photo, results, Steps(True, True, False, False), seed=2).ran == ["video"]


def test_without_the_cut_out_no_body_is_asked_for_and_the_result_says_so(photo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def never(*_: object) -> None:
        raise AssertionError

    monkeypatch.setattr(run_module, "follow_body", never)
    assert "background" in spin(photo, Results(), Steps(False, True, False, False)).body_note


def test_another_seed_keeps_the_body_and_the_switch_makes_another_video(photo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[int] = []
    monkeypatch.setattr(run_module, "follow_body", lambda *_: asked.append(1) or [])
    results: Results = Results()
    steps: Steps = Steps(True, True, False, False)
    spin(photo, results, steps)
    spin(photo, results, steps, seed=2)
    assert len(asked) == 1
    with rr.RecordingStream("test"):
        off: RunResult = run(SpinConfig(photo, photo.parent / "out", 1, follow_body=False, steps=steps), Models(), results, lambda _: None)
    assert off.ran == ["video"] and off.body_note == ""
