"""Behavior checks for MOV video-track preparation."""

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


if __name__ == "__main__":
    unittest.main()
