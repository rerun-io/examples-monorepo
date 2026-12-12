"""FORM-HOI masks: HDF5 frames to palette PNGs, and the reader's row index to the episode's timelines."""

import io
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from PIL import Image

E2E_EPISODE: Path = Path("/mnt/nas/ssd-8tb/scratch/form-hoi-probe/episode/2026-04-07_13-27-49_big_fish_hook_rotate_01")


def test_png_column_quarter_size_and_majority() -> None:
    """Bug: the PNG keeps the wrong shape (rows and columns swapped, or full size), or a block that is mostly background is drawn as inside."""
    from dataforge.datasets.form_hoi_masks import png_column

    mask = np.zeros((8, 12), dtype=np.uint8)
    mask[0:4, 0:4] = 255  # one whole 4x4 block inside
    mask[4:8, 8:9] = 255  # a quarter of a block: outside
    frames = pa.array([mask.reshape(-1), np.zeros(96, dtype=np.uint8)], type=pa.list_(pa.uint8()))
    blobs = png_column(frames, size=(3, 2), colour=(1, 2, 3))
    assert len(blobs) == 2
    first = np.array(Image.open(io.BytesIO(blobs[0].values.to_numpy().tobytes())))
    assert first.shape == (2, 3)
    assert first.tolist() == [[1, 0, 0], [0, 0, 0]]


def test_retime_row_index_to_episode_timelines() -> None:
    """Bug: masks stay on the reader's ``row_index`` timeline (invisible on ``video_time``) or land off the frames' i / 30 s."""
    import rerun as rr
    import rerun.chunk as rrc

    from dataforge.datasets.form_hoi_masks import retime

    chunk = rrc.Chunk.from_columns(
        "/m", indexes=[rr.TimeColumn("row_index", sequence=[0, 1, 30])], columns=rr.Scalars.columns(scalars=[0.0, 1.0, 2.0])
    )
    (out,) = retime(chunk)
    batch = out.to_record_batch()
    assert set(out.timeline_names) == {"frame_index", "video_time"}
    assert batch.column("frame_index").to_pylist() == [0, 1, 30]
    assert batch.column("video_time").cast(pa.int64()).to_pylist() == [0, 33_333_333, 1_000_000_000]


@pytest.mark.integration
def test_probe_mask_stream_counts() -> None:
    """Bug: the reader or the lens drops or repeats mask frames, so masks drift off the video."""
    if not E2E_EPISODE.is_dir():
        pytest.skip(f"probe episode {E2E_EPISODE} is absent")
    from dataforge.datasets.form_hoi_masks import mask_stream
    from dataforge.datasets.form_hoi_source import read_episode

    episode = read_episode(E2E_EPISODE)
    chunks = mask_stream(episode, episode.cameras[1], "human").to_chunks()
    assert sum(chunk.num_rows for chunk in chunks) == episode.count
    assert all(set(chunk.timeline_names) == {"frame_index", "video_time"} for chunk in chunks)
