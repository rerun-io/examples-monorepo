"""The colsfm CLI: `run` (a cuSFM input folder), `catalog` (a Rerun catalog segment), `calibrate` (an uncalibrated rig on a
catalog segment) and `stage` (one cheap stage).

`run` and `catalog` with no other flag run the fast full pipeline: RaCo-ALIKED features, hybrid matching (guided MNN,
FlexGlue revisit anchors and batched LightGlue+, all on TensorRT), loop closure, CASPAR bundle adjustment (no closing Ceres solve; `--caspar-ceres-polish` adds one), and the regularised rig-extrinsic refinement. Every one
of those is a flag with a `--no-` or a `pycolmap`/`ceres` spelling (`colsfm.run_config.PipelineOptions`). The RaCo graphs
come from `pixi run -e colsfm colsfm-raco-export` and FlexGlue's from `colsfm-download-flexglue`; a missing graph stops the
run and names those tasks.

`catalog` reads the rig, the video and the initial trajectory from a catalog segment (`colsfm.catalog`), runs the
pipeline on the decoded keyframes, and writes the run as a `/world/runs/colsfm` layer of that segment
(`colsfm.rerun_layer`).

`calibrate` estimates the rig's intrinsics and extrinsics on a window of a catalog segment and writes them as a
calibration layer (`colsfm.calibrate`) in its first camera's frame and its own scale, which `catalog` refuses to compose
with a metric trajectory (`metric_scale=False`).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, TypeAlias

import tyro
from rerun.catalog import CatalogClient
from simplecv.catalog_layers import register_layer
from simplecv.run_record import RunStart, start_run

from colsfm import DATA_DIR, MODEL_DIR_ENV
from colsfm.benchmark import RunArtifacts
from colsfm.calibrate import CalibrateOptions, calibrate
from colsfm.catalog import CatalogInputConfig, PreparedInput, prepare_catalog_input, serve_catalog_input
from colsfm.export import RuntimeRecord
from colsfm.frame_manifest import FRAME_SOURCE_FILE, read_manifest
from colsfm.mapping import MappingResult
from colsfm.pipeline import PipelineObserver, StageResult, run_pipeline, run_stage
from colsfm.rerun_layer import DEFAULT_SOURCE, LayerSummary, write_run_layer
from colsfm.run_config import PipelineOptions, SelectionOptions
from colsfm.run_lifecycle import SUMMARY_NAME, CheapStageName
from colsfm.run_report import PipelineSummary
from colsfm.runtime import stage_runtime_seconds
from colsfm.stages import ExportStageResult

UNSET_DIR: Path = Path("<from-catalog>")
"""Placeholder for the two directories `catalog` fills in itself."""


@dataclass(frozen=True, slots=True)
class RunCommand:
    """Run all eight stages over one cuSFM input folder (`frames_meta.json` plus images)."""

    options: tyro.conf.OmitArgPrefixes[PipelineOptions]
    """Input, output, config directory and the per-stage knobs."""

    def execute(self) -> None:
        """Run the pipeline and print where the summary landed."""
        summary: PipelineSummary = run_pipeline(self.options)
        print(f"[colsfm] summary written to {summary.options.output_dir / SUMMARY_NAME}")


class LayerObserver(PipelineObserver):
    """Retain the final aligned model only for runs that immediately write a layer."""

    def __init__(self) -> None:
        self.export: ExportStageResult | None = None
        self.mapping: MappingResult | None = None

    def on_export(self, result: ExportStageResult, mapping: MappingResult) -> None:
        self.export = result
        self.mapping = mapping

    def artifacts(self, summary: PipelineSummary) -> RunArtifacts:
        """Build `RunArtifacts` via the shared `RunArtifacts.from_run` convention."""
        if self.export is None or self.mapping is None:
            raise RuntimeError("LayerObserver.artifacts() called before export stage completed")
        return RunArtifacts.from_run(
            name=DEFAULT_SOURCE,
            run_dir=summary.options.output_dir,
            reconstruction=self.mapping.reconstruction,
            frames_meta=self.export.optimised,
            every_frame=self.export.every_frame,
            runtime_seconds_by_stage=stage_runtime_seconds([RuntimeRecord(stage, seconds) for stage, seconds in summary.stage_seconds.items()]),
        )


@dataclass(frozen=True)
class CatalogCommand:
    """Read a catalog segment, run all eight stages on it, and write the run as a layer of that segment (registered as
    ``colsfm`` when the input is a catalog segment, not local files)."""

    source: CatalogInputConfig
    """Segment (on a catalog, or a local base rrd plus layer rrds), cameras, initial trajectory and sampling."""
    options: PipelineOptions = field(default_factory=lambda: PipelineOptions(input_dir=UNSET_DIR, output_dir=UNSET_DIR))
    """The per-stage knobs; `input_dir` and `output_dir` are set from the segment unless given."""
    layer_path: Path | None = None
    """Where the layer `.rrd` goes; `packages/colsfm/data/rrd/<segment>.colsfm.rrd` by default."""
    view_rig: bool = True
    """Also log `rig_view` (`colsfm.rerun_layer.log_view_rig`) when the segment has viewing faces (`pinhole/video_view`)."""

    def execute(self) -> None:
        """Prepare the input, run the pipeline and write the layer (a local input is served for the whole run)."""
        run: RunStart = start_run(self, source=Path(__file__), environment=(MODEL_DIR_ENV,))
        with serve_catalog_input(self.source) as source:
            self._run(source, run)

    def _run(self, source: CatalogInputConfig, run: RunStart) -> None:
        prepared: PreparedInput = prepare_catalog_input(source, view_rig=self.view_rig)
        output_dir: Path = (
            DATA_DIR / "runs" / prepared.input_dir.name if self.options.output_dir == UNSET_DIR else self.options.output_dir
        )
        options: PipelineOptions = dataclasses.replace(self.options, input_dir=prepared.input_dir, output_dir=output_dir)
        observer: LayerObserver = LayerObserver()
        summary: PipelineSummary = run_pipeline(options, observer)
        print(f"[colsfm] summary written to {summary.options.output_dir / SUMMARY_NAME}")
        layer_path: Path = self.layer_path or DATA_DIR / "rrd" / f"{prepared.input_dir.name}.colsfm.rrd"
        layer: LayerSummary = write_run_layer(
            output_dir,
            layer_path,
            artifacts=observer.artifacts(summary),
            segment=source.segment,
            timeline=source.timeline,
            frames=read_manifest(prepared.input_dir / FRAME_SOURCE_FILE),
            view=prepared.view,
            record=dataclasses.replace(run, config=repr(dataclasses.replace(self, source=source, options=options))).finish(DEFAULT_SOURCE, source.segment),
        )
        print(
            f"[colsfm] layer {layer.path}: {layer.num_rig_poses} rig poses, {layer.num_points} points, "
            f"{layer.metrics.registered_images} registered images, {layer.metrics.mean_reprojection_error_px:.3f} px"
        )
        # A local input is served by a private catalog that ends with this run; only a real catalog keeps the layer.
        if self.source.rrd is None:
            register_layer(CatalogClient(source.catalog_url).get_dataset(name=source.dataset), [layer.path], DEFAULT_SOURCE)
            print(f"[colsfm] registered {layer.path} as layer {DEFAULT_SOURCE} of {source.segment}")


@dataclass(frozen=True, slots=True)
class CalibrateCommand:
    """Estimate an uncalibrated rig's intrinsics and extrinsics on a window of a catalog segment, as a calibration layer."""

    source: CatalogInputConfig
    """Segment and cameras; the window is the trimmed segment. The trajectory, stride and recorded calibration are not read."""
    options: CalibrateOptions = field(default_factory=CalibrateOptions)
    """Model, number of rig frames and outputs."""

    def execute(self) -> None:
        """Serve a local input for the whole calibration, then calibrate."""
        with serve_catalog_input(self.source) as source:
            calibrate(source, self.options)


@dataclass(frozen=True, slots=True)
class StageCommand:
    """Run one metadata-only stage, without touching images or a GPU."""

    options: tyro.conf.OmitArgPrefixes[SelectionOptions]
    """The input directory, the config profile and the three selection gates."""
    stage: CheapStageName = "keyframe_selection"
    """Which stage to run on its own."""

    def execute(self) -> None:
        """Run the stage and print its counts."""
        result: StageResult = run_stage(self.options, self.stage)
        print(f"[colsfm] {result.stage}: {result.num_selected_keyframes} keyframes, {result.num_pairs} pairs")


Command: TypeAlias = (
    Annotated[RunCommand, tyro.conf.subcommand("run", description="Run the whole pipeline on a cuSFM input folder")]
    | Annotated[CatalogCommand, tyro.conf.subcommand("catalog", description="Run the whole pipeline on a catalog segment")]
    | Annotated[CalibrateCommand, tyro.conf.subcommand("calibrate", description="Estimate an uncalibrated rig's intrinsics and extrinsics")]
    | Annotated[StageCommand, tyro.conf.subcommand("stage", description="Run one metadata-only stage")]
)
"""The subcommands the CLI offers."""


def main(command: Command) -> None:
    """Run the chosen subcommand.

    Args:
        command: The parsed subcommand.
    """
    command.execute()
