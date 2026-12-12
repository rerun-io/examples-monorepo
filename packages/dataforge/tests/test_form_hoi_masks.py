"""FORM-HOI masks: HDF5 frames to palette PNGs, and the reader's row index to the episode's timelines."""

import io
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from conftest import FORM_HOI_PROBE
from PIL import Image


def test_png_column_keeps_every_source_pixel() -> None:
    """Bug: the PNG swaps rows and columns, shrinks the mask, or loses a one-pixel detail of the source."""
    from dataforge.datasets.form_hoi_layers import png_column

    mask = np.zeros((8, 12), dtype=np.uint8)
    mask[0:4, 0:4] = 255
    mask[7, 11] = 255  # one pixel in the far corner
    frames = pa.array([mask.reshape(-1), np.zeros(96, dtype=np.uint8)], type=pa.list_(pa.uint8()))
    blobs = png_column(frames, size=(12, 8), colour=(1, 2, 3))
    assert len(blobs) == 2
    first = np.array(Image.open(io.BytesIO(blobs[0].values.to_numpy().tobytes())))
    np.testing.assert_array_equal(first, (mask == 255).astype(np.uint8))


def test_retime_row_index_to_episode_timelines() -> None:
    """Bug: masks stay on the reader's ``row_index`` timeline (invisible on ``video_time``) or land off the frames' i / 30 s."""
    import rerun as rr
    import rerun.chunk as rrc

    from dataforge.datasets.form_hoi_layers import retime

    chunk = rrc.Chunk.from_columns(
        "/m", indexes=[rr.TimeColumn("row_index", sequence=[0, 1, 30])], columns=rr.Scalars.columns(scalars=[0.0, 1.0, 2.0])
    )
    (out,) = retime(chunk)
    batch = out.to_record_batch()
    assert set(out.timeline_names) == {"frame_index", "video_time"}
    assert batch.column("frame_index").to_pylist() == [0, 1, 30]
    assert batch.column("video_time").cast(pa.int64()).to_pylist() == [0, 33_333_333, 1_000_000_000]
    static_chunk = rrc.Chunk.from_columns("/m", indexes=[], columns=rr.Scalars.columns(scalars=[0.0]))
    with pytest.raises(ValueError, match="missing row_index"):
        retime(static_chunk)


def test_mask_hdf5_shape_rejects_missing_attributes_and_swapped_axes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches P1-15: missing width/height properties or equal-area swapped (h, w) mask axes must be rejected."""
    import rerun as rr
    import rerun.chunk as rrc

    from dataforge.datasets import form_hoi_layers

    class FakeReader:
        def __init__(self, chunks: list[rrc.Chunk]) -> None:
            self._chunks = chunks

        def stream(self, **kwargs: object) -> "FakeReader":
            return self

        def filter(self, **kwargs: object) -> "FakeReader":
            return self

        def to_chunks(self) -> list[rrc.Chunk]:
            return self._chunks

    # Missing width/height properties rejected.
    monkeypatch.setattr(form_hoi_layers, "Hdf5Reader", lambda path: FakeReader([]))
    with pytest.raises(ValueError, match="missing width/height"):
        form_hoi_layers._check_mask_hdf5_shape(tmp_path / "m.h5", (1536, 1152))

    # Swapped (1152, 1536) equal-area dimensions rejected.
    swapped = rrc.Chunk.from_columns(
        "/mask/__hdf5_properties",
        indexes=[],
        columns=rr.AnyValues.columns(width=pa.array([[1152]]), height=pa.array([[1536]])),
    )
    monkeypatch.setattr(form_hoi_layers, "Hdf5Reader", lambda path: FakeReader([swapped]))
    with pytest.raises(ValueError, match="disagree with camera"):
        form_hoi_layers._check_mask_hdf5_shape(tmp_path / "m.h5", (1536, 1152))


@pytest.mark.integration
def test_probe_mask_stream_counts() -> None:
    """Bug: the reader or the lens drops or repeats mask frames, so masks drift off the video."""
    if not FORM_HOI_PROBE.is_dir():
        pytest.skip(f"probe episode {FORM_HOI_PROBE} is absent")
    from dataforge.datasets.form_hoi_layers import mask_stream
    from dataforge.datasets.form_hoi_source import read_episode

    episode = read_episode(FORM_HOI_PROBE)
    chunks = mask_stream(episode, episode.cameras[1], "human").to_chunks()
    assert sum(chunk.num_rows for chunk in chunks) == episode.count
    assert all(set(chunk.timeline_names) == {"frame_index", "video_time"} for chunk in chunks)


@pytest.mark.integration
def test_probe_mask_frames_are_the_layers_frames() -> None:
    """Bug: the measurement reader reads the HDF5 properties as a frame, or a frame other than the layer's, so the
    alignment numbers measure the bodies against the wrong mask."""
    if not FORM_HOI_PROBE.is_dir():
        pytest.skip(f"probe episode {FORM_HOI_PROBE} is absent")
    from dataforge.datasets.form_hoi_layers import mask_frames, mask_stream
    from dataforge.datasets.form_hoi_source import read_episode

    episode = read_episode(FORM_HOI_PROBE)
    camera = episode.cameras[1]
    frames = list(mask_frames(episode.human_mask_path(camera.view), (camera.width, camera.height)))
    assert len(frames) == episode.count and frames[0].shape == (camera.height, camera.width) and frames[0].dtype == bool
    first = mask_stream(episode, camera, "human").to_chunks()[0].to_record_batch()
    blob = next(name for name in first.schema.names if name.endswith("EncodedImage:blob"))
    png = np.asarray(Image.open(io.BytesIO(bytes(first.column(blob).to_pylist()[0][0]))))
    np.testing.assert_array_equal(png > 0, frames[0])
