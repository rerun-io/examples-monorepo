"""The person_to_4d flow, from a person video: 4DAnyone novel views and the trained 4D person, in one step.

The step is the live CLI's own run, ``fdanyone-run --train``: each stage (base, detect, body, skeletons, denoise, views,
mattes, prior, train, asog) registers its layer on segment ``<clip>__v06-seed<seed>-<run id>`` as it ends, so the CLI, the
app and the flow give one catalog layout. The person trains in the same process because its inputs, upstream's run
directory, are scratch of that process; the step checks ``asog``, the last layer. The task runs in env
``fdanyone-rerun``, which composes feature ``open4dgs``.
"""

import re
from pathlib import Path

from pipelines.step import Step, Task

ENVIRONMENT: str = "fdanyone-rerun"
DATASET: str = "fdanyone-views"
"""The flow's default dataset."""
VIEWS_PER_LAYER: int = 6
"""The views of the one ring the flow asks fdanyone-run for (fdanyone_rerun.core.ViewLayout): the segment id names this
count, so the flow passes the layout rather than relying on the stage's default."""
LAYER_PITCH: int = 15
"""The ring's pitch, degrees above the subject."""


def views_segment(clip: str, seed: int, run_id: str) -> str:
    """The run's segment id (fdanyone_rerun.catalog.segment_id, with its checks, run before the flow starts rather than
    when fdanyone-run parses its flags).

    Raises:
        ValueError: If the clip name is not lower-case letters, digits and dashes, or the run id not 6 hex digits.
    """
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", clip):
        raise ValueError(f"clip name {clip!r}: use lower-case letters, digits and dashes")
    if not re.fullmatch(r"[0-9a-f]{6}", run_id):
        raise ValueError(f"run id {run_id!r}: use 6 lower-case hex digits")
    return f"{clip}__v{VIEWS_PER_LAYER:02d}-seed{seed}-{run_id}"


def flow_steps(
    *, video: Path, clip: str, seed: int, run_id: str, catalog_url: str, dataset: str = DATASET, output_root: Path, train_steps: int | None = None
) -> tuple[Step, ...]:
    """The steps of one run of the flow, in order.

    Args:
        video: The person video (one person, at least 121 frames).
        clip: Short name of the clip (lower-case letters, digits and dashes), the first part of the segment id.
        seed: 4DAnyone's noise seed.
        run_id: Six hex digits, the last part of the segment id (one segment per run).
        catalog_url: The catalog every layer registers on; the server must read the layer files at their paths.
        dataset: The catalog dataset of the segment (created when missing).
        output_root: Where the layer files go (``<output_root>/layers``).
        train_steps: TRiGS steps, with the schedule spanning them; None trains the app's 4D person
            (fdanyone_rerun.person4d.PersonConfig).

    Returns:
        The steps.
    """
    segment: str = views_segment(clip, seed, run_id)
    steps: tuple[str, ...] = () if train_steps is None else ("--person.train.steps", str(train_steps), "--person.train.schedule-steps", "None")
    run: Step = Step("run", "asog", dataset, segment, (
        Task(ENVIRONMENT, "fdanyone-run", (
            "--run.video", str(video.resolve()), "--run.seed", str(seed), "--run.clip", clip, "--run.run-id", run_id,
            "--run.layout.views-per-layer", str(VIEWS_PER_LAYER), "--run.layout.layer-pitches", str(LAYER_PITCH),
            "--train", *steps, "--rr-config.headless",
            "--catalog-url", catalog_url, "--dataset", dataset, "--layers-dir", str(output_root.resolve() / "layers"),
        )),
    ))  # fmt: skip
    return (run,)
