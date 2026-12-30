"""Reading and writing video files: every frame, the right colours, the sound."""

import subprocess
from pathlib import Path

import pytest
import torch

from h3_edit.video import Video, VideoWriter, read_video


def probe(path: Path, what: str, stream: str = "v") -> str:
    command: list[str] = ["ffprobe", "-v", "error", "-count_packets", "-select_streams", stream, "-show_entries", f"stream={what}", "-of", "csv=p=0", str(path)]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Two seconds at 30 fps with a tone: a moving bar, 160x120."""
    path: Path = tmp_path_factory.mktemp("clip") / "in.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=30:duration=2", "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)], check=True)  # fmt: skip
    return path


def test_a_video_is_all_its_frames(clip: Path) -> None:
    video: Video = read_video(clip)
    assert video.frames.shape == (60, 3, 120, 160) and video.frames.dtype == torch.uint8
    assert video.fps == pytest.approx(30.0, abs=1e-3)


def test_too_long_a_video_is_refused_before_it_is_read(clip: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("h3_edit.video.MAX_FRAMES", 59)
    with pytest.raises(ValueError, match="60 frames"):
        read_video(clip)


def test_a_video_too_large_for_the_ram_is_refused_before_it_is_read(clip: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("h3_edit.video.MAX_BYTES", 60 * 120 * 160 * 3 - 1)
    with pytest.raises(ValueError, match="too large"):
        read_video(clip)


def test_a_file_without_video_says_so(tmp_path: Path) -> None:
    path: Path = tmp_path / "text.mp4"
    path.write_text("no video")
    with pytest.raises(ValueError, match="text.mp4"):
        read_video(path)


def test_the_written_video_has_the_frames_the_rate_and_the_sound(clip: Path, tmp_path: Path) -> None:
    colours: torch.Tensor = torch.tensor([[200, 30, 40], [20, 180, 60], [30, 60, 210]], dtype=torch.uint8)
    frames: torch.Tensor = colours.repeat(20, 1)[:, :, None, None].expand(-1, -1, 128, 96).contiguous()
    path: Path = tmp_path / "out.mp4"
    with VideoWriter(path, (96, 128), fps=30.0, sound=clip) as writer:
        writer.write(frames[:17])
        writer.write(frames[17:])
    assert probe(path, "width,height,nb_read_packets,avg_frame_rate") == "96,128,30/1,60"
    assert probe(path, "codec_name", "a") == "aac"
    back: torch.Tensor = read_video(path).frames.float().mean(dim=(2, 3))
    assert (back - frames.float().mean(dim=(2, 3))).abs().max() < 3  # a wrong colour matrix is off by 10 and more


def test_a_stopped_run_leaves_no_file(tmp_path: Path) -> None:
    path: Path = tmp_path / "out.mp4"
    with pytest.raises(RuntimeError, match="stop"), VideoWriter(path, (96, 128), fps=24.0) as writer:
        writer.write(torch.zeros(3, 3, 128, 96, dtype=torch.uint8))
        raise RuntimeError("stop")
    assert list(tmp_path.iterdir()) == []


def test_a_video_without_sound_stays_silent(tmp_path: Path) -> None:
    first, second = tmp_path / "first.mp4", tmp_path / "second.mp4"
    with VideoWriter(first, (96, 128), fps=24.0) as writer:
        writer.write(torch.zeros(5, 3, 128, 96, dtype=torch.uint8))
    with VideoWriter(second, (96, 128), fps=24.0, sound=first) as writer:
        writer.write(torch.zeros(5, 3, 128, 96, dtype=torch.uint8))
    assert probe(second, "codec_name", "a") == ""


def test_two_runs_with_the_same_name_do_not_mix(tmp_path: Path) -> None:
    path: Path = tmp_path / "out.mp4"
    with VideoWriter(path, (64, 48), fps=24.0) as first:
        first.write(torch.full((10, 3, 48, 64), 40, dtype=torch.uint8))
        with VideoWriter(path, (64, 48), fps=24.0) as second:
            second.write(torch.full((20, 3, 48, 64), 200, dtype=torch.uint8))
        assert len(read_video(path).frames) == 20
        first.write(torch.full((5, 3, 48, 64), 40, dtype=torch.uint8))
    last: torch.Tensor = read_video(path).frames
    assert len(last) == 15 and last.float().mean() < 60
    assert [file.name for file in tmp_path.iterdir()] == ["out.mp4"]
