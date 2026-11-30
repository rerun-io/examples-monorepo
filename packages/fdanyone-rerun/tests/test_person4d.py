"""The 4D person on the example run (GPU, weights): trained on the six views, logged as Animated SOG, and stoppable."""

import threading
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import rerun as rr

pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (fdanyone-rerun envs)")

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from fdanyone_rerun.person4d import PersonConfig, PersonObserver


def _short(steps: int) -> "PersonConfig":
    import dataclasses

    from fdanyone_rerun.person4d import PersonConfig

    return dataclasses.replace(PersonConfig().with_steps(steps), prior=False, preview_every=100, report_every=100)


def _inline_observer(recording: rr.RecordingStream) -> "PersonObserver":
    """Each training step logged into ``recording`` on the training thread, and nothing else (no logging thread)."""
    from fdanyone_rerun.person4d import PersonObserver
    from fdanyone_rerun.rerun_log import log_train_step

    return PersonObserver(
        on_stage=lambda _name: None,
        on_matte=lambda _view, _mattes: None,
        on_prior_view=lambda _view, _depth, _normals: None,
        on_train_step=lambda step: log_train_step(step, recording),
    )


def test_the_person_goes_into_the_recording_only(example_run: Path, tmp_path: Path) -> None:
    from rerun.chunk import RrdReader

    from fdanyone_rerun.person4d import log_person, train_person
    from fdanyone_rerun.rerun_log import SPLATS, TRAIN_PREVIEW_FRONT, TRAIN_PREVIEW_SIDE, TRAIN_SCALARS, TRAIN_SPLATS

    before: set[Path] = set(example_run.rglob("*"))
    recording = rr.RecordingStream("fdanyone-rerun-test")
    recording.save(tmp_path / "person.rrd")
    lines: list[str] = []
    person = train_person(example_run, _short(300), "example", report=lines.append, observer=_inline_observer(recording))
    log_person(person, recording)
    summary = person.summary
    recording.flush()
    recording.disconnect()

    rows: dict[str, int] = {}
    columns: set[str] = set()
    for chunk in RrdReader(tmp_path / "person.rrd").stream().to_chunks():
        batch = chunk.to_record_batch()
        if not chunk.is_static:  # timed rows only: the snapshot's view coordinates are static
            rows[str(chunk.entity_path)] = rows.get(str(chunk.entity_path), 0) + batch.num_rows
        if str(chunk.entity_path) == SPLATS:
            columns |= set(batch.schema.names)
    assert any("AnimatedSogSplats3D:asog" in name for name in columns)
    assert any("GaussianSplats3D:centers" in name for name in columns)  # the stock viewer's one-pose preview
    assert rows[TRAIN_PREVIEW_FRONT] == rows[TRAIN_PREVIEW_SIDE] == 3  # steps 100, 200, 300
    assert rows[TRAIN_SPLATS] == 1, "one snapshot: the last step (300 < snapshot_every)"
    assert f"{TRAIN_SCALARS}/loss/rgb" in rows, "every scalar of the trainer, the RGB loss among them"
    assert summary.steps == 300 and summary.asog_rows > 0 and summary.asog_bytes > 0
    assert any(line.startswith("train step 300 / 300") for line in lines)
    assert set(example_run.rglob("*")) == before  # no .asog, checkpoint or mask files next to the run


def test_stop_ends_the_training(example_run: Path, tmp_path: Path) -> None:
    from fdanyone.errors import RunCancelled
    from fdanyone_rerun.person4d import train_person

    cancel = threading.Event()

    def report(line: str) -> None:
        if line.startswith("train step 100 "):
            cancel.set()

    recording = rr.RecordingStream("fdanyone-rerun-test")
    recording.memory_recording()
    with pytest.raises(RunCancelled):
        train_person(example_run, _short(5_000), "example", report=report, cancel=cancel)
