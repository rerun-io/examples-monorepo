"""The depth-comparison app: one photo, two depth models, each result in the embedded Rerun viewer as soon as it is ready.

A run predicts in a worker thread, the quick model first, then the normals, and :func:`run_app` moves the recording's bytes
into the viewer. Every run of a page uses that page's recording id and the same static entities, so the browser
drops the last result instead of collecting them (about 100 MB per run). The look is our apps' shared one
(:mod:`simplecv.app_theme`).
"""

import gc
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal, TypeAlias

import cv2
import gradio as gr
import numpy as np
import rerun as rr
import torch
from gradio_rerun import Rerun
from jaxtyping import Float32, UInt8
from simplecv.app_theme import APP_CSS, app_title, run_table

from monopriors.models.marigold_v2 import MAX_LONG_SIDE, MarigoldV2Backend
from monopriors.models.metric_depth import (
    BaseMetricPredictor,
    BaseMetricPredictorConfig,
    MetricDepthPrediction,
    metric_predictor_defaults,
)
from monopriors.models.relative_depth import (
    BaseRelativePredictor,
    BaseRelativePredictorConfig,
    MarigoldV2RelativeConfig,
    RelativeDepthPrediction,
    relative_predictor_defaults,
)
from monopriors.models.surface_normal import (
    BaseNormalPredictor,
    BaseNormalPredictorConfig,
    MarigoldV2NormalConfig,
    SurfaceNormalPrediction,
    normal_predictor_defaults,
)
from monopriors.rr_logging_utils import (
    COMPARE_SLOTS,
    SceneExtent,
    create_compare_depth_blueprint,
    log_compare_normals,
    log_compare_pred,
    scene_extent,
    side_by_side_offset,
    start_comparison,
)

# Beartype runs only under pytest; its violations must not become a message in the page.
BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()

DEVICE: Literal["cuda", "cpu"] = "cuda" if torch.cuda.is_available() else "cpu"
EXAMPLES_ROOT: Final[Path] = Path(__file__).resolve().parents[2] / "data" / "examples"
EXAMPLE_PATHS: Final[tuple[Path, ...]] = (
    EXAMPLES_ROOT / "single-image" / "room.jpg",
    *(
        EXAMPLES_ROOT / "marigold-v2" / "example_images" / name
        for name in ("45_portrait_curls.jpg", "12_church_ironwork.jpg", "13_glass_door.jpg", "19_burano.jpg")
    ),
)
"""A room, a face, thin structures, glass and outdoors; the download tasks of ``monoprior-depth-compare-app`` fetch them."""
PUMP_SECONDS: float = 0.1
"""How often new recording bytes and the elapsed time go to the page."""
MODEL_NAMES: Final[dict[str, str]] = {
    "marigold-v2": "Marigold V2",
    "marigold-v2-torch": "Marigold V2 (PyTorch)",
    "marigold-v2-see-through": "Marigold V2 see-through",
    "moge-v2": "MoGe V2",
    "moge-v2-metric": "MoGe V2 metric",
    "moge-v1": "MoGe V1",
    "unidepth-metric": "UniDepth metric",
    "unidepth-relative": "UniDepth",
    "depth-anything-v2": "Depth Anything V2",
    "depth-anything-v1": "Depth Anything V1",
    "zipdepth": "ZipDepth",
}
"""The depth models on offer and their names on the page."""
TORCH_CONFIGS: Final[dict[str, BaseRelativePredictorConfig | BaseNormalPredictorConfig]] = {
    "marigold-v2-torch": MarigoldV2RelativeConfig(backend="torch"),
    "marigold-v2-torch-normal": MarigoldV2NormalConfig(backend="torch"),
}
"""Marigold V2 in PyTorch, to compare with the registered default, which runs in TensorRT."""
BACKEND_NAMES: Final[dict[MarigoldV2Backend, str]] = {"tensorrt": "TensorRT", "torch": "PyTorch"}
DEFAULT_MODELS: Final[tuple[str, str]] = ("marigold-v2", "moge-v2")
"""The left and the right model of a new page."""
NORMALS_OF: Final[dict[str, str]] = {
    "marigold-v2": "marigold-v2-normal",
    "marigold-v2-torch": "marigold-v2-torch-normal",
    "marigold-v2-see-through": "marigold-v2-normal",
    "moge-v2": "moge-v2-normal",
    "moge-v2-metric": "moge-v2-normal",
}
"""Depth models with a normal predictor from the same weights."""
READY: Final[str] = "Pick an example, or drop or paste a photo, then press Run."
DESCRIPTION: Final[str] = (
    app_title("Depth comparison") + "\n\n"
    "**Pick a photo, then press Run:** each model shows as soon as it is ready. Both scenes stand at the same median distance, so compare "
    "shape and detail, not size. **Marigold V2 borrows its focal length, depth range and sky from MoGe V2**, so agreement on those means nothing."
)
PAGE_CSS: Final[str] = (
    APP_CSS
    + """
#examples .gallery:has(> .gallery-item) { grid-template-columns: repeat(5, minmax(0, 1fr)); }
#examples .gallery-item .container { height: 56px !important; max-width: none !important; }
#examples .gallery-item > span, #examples .gallery-item > * { width: 100%; }
#left-column { gap: 0.75rem; }
#left-column .tabitem { padding: 0.75rem 0 0; }
#left-column .tabitem > .column { gap: 0.75rem; }
#source-photo { height: clamp(120px, calc(100vh - 560px), 300px) !important; }
html { color-scheme: dark; }
.gradio-container { padding: 0.5rem 1rem !important; }
.gradio-container .main.fillable { padding: 0.25rem 0 !important; }
#left-column .tab-wrapper { margin-bottom: 0; padding-bottom: 0; }
#run-status { min-height: 3.4rem; padding: 0.5rem 0.85rem; }
#run-status p { font-size: 0.92rem; }
/* Two columns: the window decides the height, never the content, so the page itself does not scroll. In a very short
   window the open tab scrolls by itself, and Run and the status stay in sight. */
@media (min-width: 1001px) {
    #main-row { flex: 1 1 0 !important; height: 0; min-height: 22rem; }
}
/* One column: the viewer comes under the controls and takes the rest of an iPad's window; a phone scrolls. */
@media (max-width: 1000px) {
    #main-row { flex-direction: column; flex-wrap: nowrap; }
    #main-row > * { width: 100%; flex: none !important; }
    #left-column { height: auto; max-height: none; overflow: visible; }
    #source-photo { height: 150px !important; }
    #viewer { height: max(26rem, calc(100vh - 700px)) !important; flex: none; }
}
"""
)
"""The shared look; the five examples in one row, and a photo that gives way so that the page fits a laptop's window."""

PredictorConfig: TypeAlias = BaseMetricPredictorConfig | BaseRelativePredictorConfig | BaseNormalPredictorConfig
PREDICTOR_CONFIGS: Final[dict[str, PredictorConfig]] = (
    metric_predictor_defaults | relative_predictor_defaults | normal_predictor_defaults | TORCH_CONFIGS
)
"""Every depth and normal model that a run can load."""
Predictor: TypeAlias = BaseMetricPredictor | BaseRelativePredictor | BaseNormalPredictor
Prediction: TypeAlias = MetricDepthPrediction | RelativeDepthPrediction | SurfaceNormalPrediction
Update: TypeAlias = str | dict[str, object]
"""A Markdown component's new text; ``gr.skip()`` for no change."""
RunYield: TypeAlias = tuple[bytes | dict[str, object], Update, Update]
"""One step of a run: Rerun bytes (``gr.skip()`` for none: the page would fetch an empty piece), the status and the table of results."""

_loaded: dict[str, Predictor] = {}
"""The predictors of the last run, kept so that the next photo does not load them again. Only the run that holds the slot touches it."""


class RunStopped(Exception):
    """The user pressed Stop, or closed the page."""


class _RunSlot:
    """One run at a time. The run's worker frees the slot when it has really ended, which can be after its page has gone."""

    def __init__(self) -> None:
        self.lock: threading.Lock = threading.Lock()
        self.stop: threading.Event = threading.Event()
        """The latest run's stop event."""


SLOT: _RunSlot = _RunSlot()


@dataclass(slots=True)
class Progress:
    """What the worker tells the page. The worker writes, the page's generator reads."""

    activity: str = "Starting"
    """What happens now."""
    rows: list[tuple[str, str]] = field(default_factory=list)
    """The finished steps for the table of results: name and time."""
    status: list[str] = field(default_factory=list)
    """What the status line says of them: the depth maps and the failures. The times of the normals stand in the table only."""


@dataclass(frozen=True, slots=True)
class Comparison:
    """One run: a photo and the settings."""

    rgb: UInt8[np.ndarray, "h w 3"]
    """The photo, at most ``MAX_LONG_SIDE`` long: Marigold V2 works up to that size, the other models below it."""
    models: tuple[str, str]
    """The left and the right depth model, keys of :data:`MODEL_NAMES`."""
    with_normals: bool
    """Also predict normals for the models that have them, after both depth maps."""
    edge_threshold: float | None
    """Where the surface is cut at depth steps; None keeps flying pixels."""

    def __call__(self, progress: Progress, check_stop: Callable[[], None]) -> None:
        """Predict and log into the current recording, the quick model first."""
        rgb: UInt8[np.ndarray, "h w 3"] = self.rgb
        names: tuple[str, str] = (MODEL_NAMES[self.models[0]], MODEL_NAMES[self.models[1]])
        normals: dict[int, str] = {i: NORMALS_OF[model] for i, model in enumerate(self.models) if self.with_normals and model in NORMALS_OF}
        unload_all_but({*self.models, *normals.values()})
        start_comparison(rgb)
        extents: dict[int, tuple[SceneExtent, float]] = {}  # per ready slot: its scene and where it stands
        failed: dict[int, str] = {}
        if self.both_backends():
            progress.status.append("TensorRT and PyTorch take turns: the GPU holds only one.")
        for i, kind in self.steps():
            if i in failed or (kind == "normals" and i not in normals):
                continue
            name: str = names[i] if kind == "depth" else f"{names[i]} normals"
            try:
                prediction, result = predict(self.models[i] if kind == "depth" else normals[i], name, rgb, progress, check_stop)
            except BeartypeException:
                raise
            except ValueError as error:  # such as a photo of only sky, or a backend that this GPU lacks: the other model still has a result
                failed[i] = f"{name}: {error}"
                message: str = str(error).replace("|", "/").replace("\n", " ")
                progress.rows.append((name, message))
                progress.status.append(f"**{name}** {message.rstrip('.')}.")
                continue
            if isinstance(prediction, SurfaceNormalPrediction):
                log_compare_normals(COMPARE_SLOTS[i], prediction)
                progress.rows.append((name, result))
                continue
            depth: Float32[np.ndarray, "h w"] = prediction.depth if isinstance(prediction, RelativeDepthPrediction) else prediction.depth_meters
            extent: SceneExtent = scene_extent(depth, prediction.K_33)
            if not extents:
                rr.send_blueprint(create_compare_depth_blueprint(names, extent, with_normals=bool(normals)))
                x: float = side_by_side_offset(extent, extent) if i == 1 else 0.0
            else:
                # The model that is on screen stays where it is.
                other_extent, other_x = extents[1 - i]
                x = other_x + side_by_side_offset(other_extent, extent) if i == 1 else other_x - side_by_side_offset(extent, other_extent)
            extents[i] = (extent, x)
            rr.log(f"{COMPARE_SLOTS[i]}", rr.Transform3D(translation=(x, 0.0, 0.0)), static=True)
            log_compare_pred(COMPARE_SLOTS[i], depth, prediction.K_33, rgb, edge_threshold=self.edge_threshold, extent=extent)
            distance: str = f", median depth {extent.median:.2f} m" if isinstance(prediction, MetricDepthPrediction) else ""
            progress.rows.append((name, result + distance))
            progress.status.append(f"**{name}** {result}{distance}.")
        if not extents:
            raise ValueError("; ".join(failed.values()))

    def both_backends(self) -> bool:
        """Whether Marigold V2 runs in TensorRT against PyTorch."""
        return len({marigold_backend(model) for model in self.models} - {None}) == 2

    def steps(self) -> list[tuple[int, Literal["depth", "normals"]]]:
        """What to predict, in order: slot and kind. Both depth maps come first, the quick model's before the slow one's.

        Two backends of Marigold V2 do not fit on the GPU together. So each does all its work before the other loads, and
        the one that is loaded already begins.
        """
        by_speed: list[int] = sorted((0, 1), key=lambda i: marigold_backend(self.models[i]) is not None)
        if not self.both_backends():
            return [(i, "depth") for i in by_speed] + [(i, "normals") for i in by_speed]
        loaded_first: list[int] = sorted((0, 1), key=lambda i: marigold_backend(self.models[i]) != loaded_backend())
        return [(i, kind) for i in loaded_first for kind in ("depth", "normals")]


def marigold_backend(model: str) -> MarigoldV2Backend | None:
    """What runs a Marigold V2 model; None for every other model, all of which take a fraction of a second.

    The Marigold V2 predictors of one backend share a backbone, which goes with the last of them and takes about 30 s to load.
    It fills 20 to 24 GiB, so two backends never stay loaded together.
    """
    config: PredictorConfig = PREDICTOR_CONFIGS[model]
    return config.backend if isinstance(config, MarigoldV2RelativeConfig | MarigoldV2NormalConfig) else None


def load_default_models() -> None:
    """Load what a new page's first run needs, so that nobody waits for it on the page.

    A model that cannot run here says so on the terminal; the page opens all the same and offers the others.
    """
    for model in (*DEFAULT_MODELS, *(NORMALS_OF[model] for model in DEFAULT_MODELS)):
        try:
            load(model)
        except ModelUnavailable as error:
            print(f"{model}: {error}")


class ModelUnavailable(ValueError):
    """This machine cannot load a model; the message is the loader's, which names an alternative."""


def loaded_backend() -> MarigoldV2Backend | None:
    """The Marigold V2 backend in memory."""
    return next((backend for backend in map(marigold_backend, _loaded) if backend is not None), None)


def load(model: str) -> None:
    """Load a predictor. Another backend of Marigold V2 goes first: the two do not fit on the GPU together."""
    if marigold_backend(model) is not None:
        unload({other for other in _loaded if marigold_backend(other) not in (None, marigold_backend(model))})
    try:
        _loaded[model] = PREDICTOR_CONFIGS[model].setup(device=DEVICE)
    except BeartypeException:
        raise
    except (RuntimeError, ValueError) as error:
        raise ModelUnavailable(str(error)) from error


def unload_all_but(models: set[str]) -> None:
    """Free the predictors that a run does not need, before it loads others."""
    # First take a Marigold backbone over from the predictors that go: that is instant.
    for model in sorted(models - _loaded.keys()):
        if marigold_backend(model) is not None and marigold_backend(model) == loaded_backend():
            load(model)
    unload(set(_loaded) - models)


def unload(models: set[str]) -> None:
    """Drop loaded predictors and give their memory back to the GPU."""
    if models:
        for model in models:
            del _loaded[model]
        gc.collect()
        torch.cuda.empty_cache()


def predict(
    model: str, name: str, rgb: UInt8[np.ndarray, "h w 3"], progress: Progress, check_stop: Callable[[], None]
) -> tuple[Prediction, str]:
    """One prediction, and its time without the time to load the model; for Marigold V2 also what ran it."""
    check_stop()
    first: str = ""
    if model not in _loaded:
        progress.activity = f"Loading {name}{' (about 30 s)' if marigold_backend(model) else ''}"
        load(model)
        first = ", first run after loading"
        check_stop()
    progress.activity = f"{name} is running"
    predictor: Predictor = _loaded[model]
    started: float = time.perf_counter()
    prediction: Prediction = predictor(rgb, None)  # every model estimates the camera itself
    seconds: float = time.perf_counter() - started
    check_stop()
    config: PredictorConfig = PREDICTOR_CONFIGS[model]
    ran: str = ""
    if isinstance(config, MarigoldV2RelativeConfig | MarigoldV2NormalConfig):  # the loader runs this or fails
        ran = f", {BACKEND_NAMES[config.backend]} {config.precision.upper()}"
    return prediction, f"{seconds:.2f} s{ran}{first}"


def clear_frames(error: BaseException | None) -> None:
    """Drop the local variables, and with them the tensors on the GPU, that a held error and the errors behind it keep alive.

    Twin of the one in vistadream's app; both belong to the run slot that the apps should share.
    """
    while error is not None:
        traceback.clear_frames(error.__traceback__)
        error = error.__cause__ or error.__context__


def recording_id(request: gr.Request | None) -> str:
    """The page's recording id: the next run of the same page replaces the last result in the viewer."""
    return f"depth-compare-{request.session_hash if request is not None and request.session_hash else uuid.uuid4().hex}"


def run_app(
    photo: UInt8[np.ndarray, "h w 3"] | None,
    left_model: str,
    right_model: str,
    with_normals: bool,
    remove_flying_pixels: bool,
    edge_threshold: float | int,
    request: gr.Request | None = None,
) -> Generator[RunYield, None, None]:
    """Compare two models on one photo and pump the recording into the viewer until the last prediction."""
    skip: dict[str, object] = gr.skip()
    if photo is None:
        yield skip, "Choose a photo first.", skip
        return
    if left_model == right_model:
        yield skip, "Choose two different models.", skip
        return
    scale: float = min(1.0, MAX_LONG_SIDE / max(photo.shape[:2]))
    if scale < 1.0:
        photo = np.asarray(cv2.resize(photo, (round(photo.shape[1] * scale), round(photo.shape[0] * scale)), interpolation=cv2.INTER_AREA), dtype=np.uint8)
    comparison: Comparison = Comparison(
        rgb=photo,
        models=(left_model, right_model),
        with_normals=with_normals,
        edge_threshold=float(edge_threshold) if remove_flying_pixels else None,
    )
    stop: threading.Event = threading.Event()
    SLOT.stop = stop  # from here on Stop means this run, also while it waits
    while not SLOT.lock.acquire(timeout=PUMP_SECONDS):
        if stop.is_set():
            yield skip, "Stopped.", skip
            return
        yield skip, "Waiting for the previous run to stop…", skip

    progress: Progress = Progress()
    errors: list[Exception] = []
    stopped: threading.Event = threading.Event()
    # The slot is ours: whatever fails before the worker owns it frees it here.
    try:
        recording: rr.RecordingStream = rr.RecordingStream("depth-compare", recording_id=recording_id(request))
        viewer_bytes: rr.BinaryStream = recording.binary_stream()

        def check_stop() -> None:
            if stop.is_set():
                raise RunStopped

        def work() -> None:
            try:
                with recording:
                    comparison(progress, check_stop)
            except RunStopped:
                stopped.set()
            except Exception as error:  # handed to the generator below, beartype violations included
                traceback.print_exc()
                clear_frames(error)
                errors.append(error)
            finally:
                SLOT.lock.release()

        worker: threading.Thread = threading.Thread(target=work, name="depth-compare", daemon=True)
        started: float = time.perf_counter()
        worker.start()
    except BaseException:
        SLOT.lock.release()
        raise

    num_rows: int = 0

    def table() -> Update:
        """The table of results; no change when no step has ended."""
        nonlocal num_rows
        if len(progress.rows) == num_rows:
            return skip
        rows: list[tuple[str, str]] = list(progress.rows)
        num_rows = len(rows)
        return run_table([("Photo", f"{comparison.rgb.shape[1]} x {comparison.rgb.shape[0]}"), *rows])

    try:
        yield skip, "Starting…", "Running…"
        last_status: str = ""
        while worker.is_alive():
            worker.join(PUMP_SECONDS)
            activity: str = f"Stopping after this step: {progress.activity}" if stop.is_set() else progress.activity
            status: str = f"{' '.join([*progress.status, activity])} ({time.perf_counter() - started:.0f} s)"
            piece: bytes | None = viewer_bytes.read()
            if piece or status != last_status or len(progress.rows) != num_rows:
                yield piece or skip, status, table()
                last_status = status
        rest: bytes | dict[str, object] = viewer_bytes.read() or skip
        wall_s: float = time.perf_counter() - started
        if errors:
            if isinstance(errors[0], BeartypeException):
                raise errors[0]
            raise gr.Error(f"The run failed: {errors[0]}") from errors[0]
        yield rest, f"{'Stopped' if stopped.is_set() else 'Done'} after {wall_s:.1f} s. {' '.join(progress.status)}", table()
    finally:
        stop.set()  # a closed page ends this generator: its worker stops after the current prediction and frees the slot


def request_stop() -> None:
    """Ask the latest run to stop. The run itself reports it, after the prediction that is running."""
    SLOT.stop.set()


def build_demo(examples: list[Path] | None = None) -> gr.Blocks:
    """The page: photo, models, Run, Stop and status on the left; the streaming Rerun viewer on the right.

    Args:
        examples: The example photos; None: those of :data:`EXAMPLE_PATHS` that exist.
    """
    photos: list[Path] = examples if examples is not None else [path for path in EXAMPLE_PATHS if path.is_file()]
    choices: list[tuple[str, str]] = [(name, model) for model, name in MODEL_NAMES.items()]
    with gr.Blocks(title="Rerun × Depth comparison", fill_width=True, fill_height=True) as demo:
        gr.Markdown(DESCRIPTION, elem_id="app-description")
        with gr.Row(elem_id="main-row", equal_height=False, scale=1):
            with gr.Column(scale=1, min_width=340, elem_id="left-column"):
                with gr.Tabs(selected="input"):
                    with gr.Tab("Input", id="input"):
                        photo: gr.Image = gr.Image(
                            value=str(photos[0]) if photos else None,
                            label="Photo (drop, paste or upload)",
                            type="numpy",
                            image_mode="RGB",
                            sources=["upload", "clipboard"],
                            elem_id="source-photo",
                        )
                        gr.Examples(examples=[[str(path)] for path in photos], inputs=[photo], cache_examples=False, elem_id="examples")
                        with gr.Row():
                            left_model: gr.Dropdown = gr.Dropdown(label="Left model", choices=choices, value=DEFAULT_MODELS[0], min_width=120)
                            right_model: gr.Dropdown = gr.Dropdown(label="Right model", choices=choices, value=DEFAULT_MODELS[1], min_width=120)
                    with gr.Tab("Settings", id="settings"):
                        with_normals: gr.Checkbox = gr.Checkbox(
                            label="Normals", value=True, info="After both depth maps; Marigold V2 takes as long again as for its depth."
                        )
                        remove_flying_pixels: gr.Checkbox = gr.Checkbox(label="Remove flying pixels", value=True)
                        edge_threshold: gr.Slider = gr.Slider(
                            0.01, 0.95, value=0.04, step=0.01, label="Flying-pixel threshold", info="Lower cuts the surface at more depth steps."
                        )
                    with gr.Tab("Results", id="results"):
                        summary: gr.Markdown = gr.Markdown("No run yet.", elem_id="run-summary")
                with gr.Row(elem_id="run-row"):
                    run_button: gr.Button = gr.Button("Run", variant="primary", min_width=120)
                    stop_button: gr.Button = gr.Button("Stop", variant="stop", min_width=120)
                status: gr.Markdown = gr.Markdown(READY, elem_id="run-status")
            with gr.Column(scale=3):
                viewer: Rerun = Rerun(
                    streaming=True, panel_states={"time": "hidden", "blueprint": "hidden", "selection": "hidden"}, height="100%", elem_id="viewer"
                )
        run_button.click(
            run_app,
            inputs=[photo, left_model, right_model, with_normals, remove_flying_pixels, edge_threshold],
            outputs=[viewer, status, summary],
            show_progress="hidden",
        )
        stop_button.click(request_stop)  # no `cancels`: the cancelled run would write its last status over ours
    return demo
