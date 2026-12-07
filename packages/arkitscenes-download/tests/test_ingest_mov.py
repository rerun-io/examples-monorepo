"""Behavior checks for MOV video-track preparation."""

import shutil
import subprocess
import unittest
from pathlib import Path

import numpy as np
import pytest
import rerun as rr
from rerun.experimental import Mp4Reader

from arkitscenes_download.ingest.mov import prepare_video_track

pytestmark = pytest.mark.integration


class IngestMovTest(unittest.TestCase):
    """Check AV1 preparation."""

    def test_prepared_track_is_av1_without_reordering_and_keeps_every_source_frame(self) -> None:
        """The encoded track holds one AV1 sample per source frame, in order, with no B-frames."""
        mov_path: Path = Path("data/raw/Training/47332195/47332195.mov")
        if not mov_path.exists():
            self.skipTest("ARKitScenes sample MOV is unavailable")

        video = prepare_video_track(mov_path, 2, 0)
        info = Mp4Reader(video.path).info()

        self.assertEqual(info.codec, rr.VideoCodec.AV1)
        self.assertFalse(info.has_b_frames)
        self.assertEqual(info.num_frames, 1080)
        self.assertEqual(len(video.frame_pts_s), 1080)
        self.assertTrue((np.diff(video.frame_pts_s) > 0.0).all())
        video.path.unlink()

    def test_trim_counts_the_hidden_preroll_and_keeps_the_right_first_image(self) -> None:
        """47332195's wide track starts with a -1/60 s pre-roll frame the MOV edit list hides from the decoder.

        Dropping two leading packets (the hidden one plus one shown frame) must start the encode on the source frame
        at 1/60 s: the encoded first image is closest to that source frame, not to its neighbours.
        """
        mov_path: Path = Path("data/raw/Training/47332195/47332195.mov")
        ffmpeg: str | None = shutil.which("ffmpeg")
        if not mov_path.exists() or ffmpeg is None:
            self.skipTest("ARKitScenes sample MOV or ffmpeg is unavailable")
        executable: str = ffmpeg

        def gray_frames(input_args: list[str], count: int) -> list[np.ndarray]:
            raw: bytes = subprocess.run(
                [executable, "-v", "error", *input_args, "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "gray", "-"], check=True, capture_output=True
            ).stdout
            return [np.frombuffer(raw[i * 1920 * 1440 : (i + 1) * 1920 * 1440], np.uint8).reshape(1440, 1920).astype(np.float32) for i in range(count)]

        video = prepare_video_track(mov_path, 0, 0, drop_leading=2)
        try:
            self.assertAlmostEqual(float(video.frame_pts_s[0]), 1.0 / 60.0, places=9)
            encoded_first: np.ndarray = gray_frames(["-i", str(video.path)], 1)[0]
        finally:
            video.path.unlink()
        shown: list[np.ndarray] = gray_frames(["-noautorotate", "-i", str(mov_path), "-map", "0:0"], 3)  # pts 0, 1/60, 2/60
        differences: list[float] = [float(np.abs(encoded_first - frame).mean()) for frame in shown]
        self.assertEqual(int(np.argmin(differences)), 1, f"mean abs difference to source frames at 0, 1/60, 2/60 s: {differences}")


if __name__ == "__main__":
    unittest.main()
