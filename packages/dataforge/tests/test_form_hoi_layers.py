"""FORM-HOI base layer writer on a synthetic episode (videos stubbed)."""

from pathlib import Path

import pytest
import rerun as rr
from test_form_hoi_source import make_episode


def test_a_video_short_of_frames_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches a colour view whose re-encode dropped frames being published: every later layer and body row would then
    sit on the wrong video frame."""
    from dataforge.datasets import form_hoi_layers
    from dataforge.datasets.form_hoi_source import read_episode
    from dataforge.identity import SequenceIdentity

    episode = read_episode(make_episode(tmp_path))
    monkeypatch.setattr(form_hoi_layers, "log_video_stream", lambda *args, **kwargs: episode.count - 1)
    with rr.RecordingStream("dataforge", recording_id="short") as recording:
        recording.save(tmp_path / "base.rrd")
        with pytest.raises(ValueError, match=f"{episode.count - 1} video samples, expected {episode.count}"):
            form_hoi_layers.write_base(recording, episode, SequenceIdentity("form-hoi", (episode.sequence_id,)))
