"""One photo to a 3D Gaussian scene: optional outpainting, depth, splats, then views of the holes filled one by one.

The CLI (``tools/run_single_img.py``) and the Gradio app (:mod:`vistadream.gradio_ui.app`) both run
:class:`SingleImagePipeline`. It logs to the current Rerun recording as it works, on the ``elapsed`` timeline (seconds since
the run started, so a replay runs at the run's own speed), and sends the layout of each part of the run when that part starts:
painting the border, building the splats, then the finished scene with a camera flight on its own ``flight`` timeline.
"""

import gc
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from timeit import default_timer as timer
from typing import Annotated, Literal, TypeAlias

import cv2
import depth_png
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import torch
import tyro
from jaxtyping import Bool, Float, Float32, Float64, UInt8, UInt16
from monopriors.depth_utils import depth_edges_mask
from monopriors.models.relative_depth import MoGeV1Predictor, RelativeDepthPrediction
from monopriors.models.relative_depth.base_relative_depth import BaseRelativePredictor
from numpy import ndarray
from PIL import Image, ImageOps
from simplecv.camera_parameters import Extrinsics, Intrinsics, PinholeParameters
from simplecv.rerun_eye_controls import eye_controls_from_pose
from simplecv.rerun_log_utils import RerunTyroConfig, log_pinhole

from vistadream.ops.connect import join_depth
from vistadream.ops.flux import DenoisingStep, FluxInpainting, FluxInpaintingConfig
from vistadream.ops.gs.basic import Activated, Camera, Frame, Gaussian_Scene, StoredSplats, render_frame, render_rgb, save_ply
from vistadream.ops.gs.sog import SplatRecorder
from vistadream.ops.gs.train import fit
from vistadream.ops.trajs import generate_trajectory
from vistadream.resize_utils import Bordered, add_border, process_image

Stage: TypeAlias = Literal["no-outpaint", "outpaint", "coarse"]
"""How far to go: the photo's own splats; plus an outpainted border; plus filled holes."""
Resolution: TypeAlias = Literal[512, 1024, 1920]
Progress: TypeAlias = Callable[[str], None]
"""Gets one line per step."""
CheckStop: TypeAlias = Callable[[], None]
"""Called several times a second, in training and in the hole search too. An exception it raises ends the run: that is how a
caller stops it."""

WORLD: Path = Path("/world")
SPLATS_ENTITY: str = f"{WORLD}/splats"
ELAPSED_TIMELINE: str = "elapsed"
FLIGHT_TIMELINE: str = "flight"
FLIGHT_FRAMES: int = 150
FLIGHT_FPS: int = 30
Part: TypeAlias = Literal["border", "start", "view"]
"""The part of the run a picture belongs to: painting the border, the first splats, or filling one view after the other.

Each part logs to its own entities (``/<part>/...``). Its pictures have their own size, and the viewer decodes the encoded
images of an entity as one video stream, which cannot change its size.
"""
LOSS_ENTITY: str = "/loss"
CANDIDATES_ENTITY: str = f"{WORLD}/candidates"
"""The cameras of the hole search, purple to yellow: brighter for more holes, green for the chosen one, grey for those ruled out."""
HOLE_RGB: tuple[int, int, int] = (255, 0, 110)
"""Marks what FLUX has to paint."""
EDGE_LOG_DEPTH: float = 0.04
"""Change of log depth per pixel above which a pixel straddles two surfaces."""
VIEW_FOV_DEG: float = 55.0
"""Vertical field of view of Rerun's 3D view."""
BACKDROP_RATIO: float = 1.2
"""Where sky goes: this many times the farthest valid depth."""
PREVIEW_JPEG_QUALITY: int = 75
"""For the pictures that show the work in progress; the photo, the outpainted picture and the flight keep 90."""


def load_photo(path: Path) -> Image.Image:
    """The photo upright (phones store the rotation in EXIF), as RGB."""
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def fill_backdrop(depth: Float32[ndarray, "h w"], valid: Bool[ndarray, "h w"]) -> Float32[ndarray, "h w"]:
    """Depth with every invalid pixel (MoGe gives sky an infinite depth) on a backdrop behind the scene.

    Raises:
        ValueError: When no pixel has a valid depth.
    """
    usable: Bool[ndarray, "h w"] = valid & np.isfinite(depth) & (depth > 0)
    if not usable.any():
        raise ValueError("no depth found in this photo")
    return np.where(usable, depth, BACKDROP_RATIO * depth[usable].max()).astype(np.float32)


def depth_edges(depth: Float32[ndarray, "h w"]) -> Bool[ndarray, "h w"]:
    """Pixels on an occlusion edge, whose splats would hang between two surfaces.

    The step is measured in log depth. The depth has no unit, and an absolute step also cuts away walls and floors that
    recede from the camera.
    """
    return depth_edges_mask(np.log(depth), threshold=EDGE_LOG_DEPTH)


def change_map(before: UInt8[ndarray, "h w 3"], after: UInt8[ndarray, "h w 3"]) -> tuple[UInt8[ndarray, "h w 3"], float]:
    """Where two predictions differ, black to yellow over 0 to 40 grey levels, and the mean difference in grey levels."""
    difference: Float32[ndarray, "h w"] = np.abs(after.astype(np.float32) - before.astype(np.float32)).mean(axis=2)
    scaled: UInt8[ndarray, "h w"] = (difference / 40.0 * 255.0).clip(0.0, 255.0).astype(np.uint8)
    picture_bgr: UInt8[ndarray, "h w 3"] = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
    return picture_bgr[..., ::-1].copy(), float(difference.mean())


def candidate_colors(ratios: Float64[ndarray, "n_poses"], chosen: int | None) -> UInt8[ndarray, "n_poses 3"]:
    """Colours of the hole search's cameras from their hole ratios (0 = ruled out): see :data:`CANDIDATES_ENTITY`."""
    colors: UInt8[ndarray, "n_poses 3"] = np.full((len(ratios), 3), 90, dtype=np.uint8)
    usable: Bool[ndarray, "n_poses"] = ratios > 0.0
    if usable.any():  # OpenCV kills the process on an empty array
        colors[usable] = cv2.applyColorMap((80 + ratios[usable] / 0.25 * 175).astype(np.uint8), cv2.COLORMAP_INFERNO)[:, 0, ::-1]
    if chosen is not None:
        colors[chosen] = (0, 255, 120)
    return colors


@dataclass(kw_only=True)
class SceneConfig:
    """What to build from which photo."""

    image_path: Path
    """The photo."""
    output_dir: Path = Path("data/outputs")
    """Gets the scene as ``scene.ply`` and ``scene.sog``."""
    stage: Stage = "no-outpaint"
    """How far to go: the photo's own splats, plus an outpainted border, plus filled holes."""
    max_resolution: Resolution = 512
    """Longest side of the working image in pixels."""
    expansion_percent: float = 0.3
    """Total growth of each side by outpainting, as a fraction."""
    n_frames: int = 10
    """Most views in the scene; stage ``coarse`` stops earlier when no view has a hole worth filling."""
    flux: Annotated[FluxInpaintingConfig, tyro.conf.arg(name="")] = field(default_factory=FluxInpaintingConfig)
    """How FLUX paints; on the command line its options have no prefix."""


@dataclass(kw_only=True)
class SingleImageConfig(SceneConfig):
    """The CLI: a scene, and where its recording goes."""

    rr_config: RerunTyroConfig


@dataclass(frozen=True, slots=True)
class SceneResult:
    """A finished run."""

    ply: Path
    sog: Path
    """The same scene, compressed: about a seventh of the size."""
    num_splats: int
    num_filled: int
    """Views whose holes were filled."""
    seconds: dict[str, float]
    """Wall time per stage, in order."""


def search_camera(first: Camera, cam_T_world: Float[ndarray, "4 4"], margin: int = 32) -> Camera:
    """A camera at ``cam_T_world`` that sees what the first frame's sees, plus ``margin`` pixels."""
    height: int = first.H + margin
    width: int = first.W + margin
    intrinsic: Float32[ndarray, "3 3"] = first.intrinsic.copy()
    intrinsic[:2, 2] = width / 2.0, height / 2.0
    return Camera(H=height, W=width, intrinsic=intrinsic, cam_T_world=cam_T_world)


def log_image(entity: str, rgb: UInt8[ndarray, "h w 3"], quality: int = 90, static: bool = False) -> None:
    rr.log(entity, rr.Image(rgb, color_model=rr.ColorModel.RGB).compress(jpeg_quality=quality), static=static)


def log_preview(entity: str, rgb: UInt8[ndarray, "h w 3"]) -> None:
    log_image(entity, rgb, PREVIEW_JPEG_QUALITY)


def log_camera(name: str, camera: Camera, frustum: float) -> None:
    """Log a camera under ``/world/<name>``; ``frustum`` is how deep it is drawn."""
    log_pinhole(
        PinholeParameters(
            name=name,
            intrinsics=Intrinsics.from_k_matrix(camera_conventions="RDF", k_matrix=camera.intrinsic, height=camera.H, width=camera.W),
            extrinsics=Extrinsics(cam_R_world=camera.cam_T_world[:3, :3], cam_t_world=camera.cam_T_world[:3, 3]),
        ),
        cam_log_path=WORLD / name,
        image_plane_distance=frustum,
    )


def log_depth(name: str, depth: Float32[ndarray, "h w"]) -> None:
    """Log the depth that the camera ``/world/<name>`` sees, as a 16-bit PNG over its own range."""
    meter: float = 65535.0 / max(float(depth.max()), 1e-6)
    steps: UInt16[ndarray, "h w"] = (depth * meter).clip(0.0, 65535.0).astype(np.uint16)
    rr.log(f"{WORLD}/{name}/pinhole/depth", rr.EncodedDepthImage(blob=depth_png.encode(steps), media_type="image/png", meter=meter))


def viewing_distance(photo: Frame) -> float:
    """How far behind the photo's camera to look from.

    Rerun's 3D view is narrower than a wide-angle photo, so from the photo's own camera only its middle shows. All the way
    back where the photo fits, the gaps behind foreground objects open up: this is half that way.
    """
    photo_tan: float = photo.camera.H / 2.0 / float(photo.camera.intrinsic[1, 1])
    view_tan: float = float(np.tan(np.radians(VIEW_FOV_DEG / 2.0)))
    return 0.5 * max(photo_tan / view_tan - 1.0, 0.0) * float(np.median(photo.dpt))


def _picture(entity: str, name: str) -> rrb.Spatial2DView:
    return rrb.Spatial2DView(origin=entity, contents=["+ $origin/**"], name=name)


def _scene_view(camera: str, distance: float, candidates: bool = False) -> rrb.Spatial3DView:
    """The splats with ``camera``'s frustum and maybe the hole search's cameras, seen from ``distance`` behind the photo's camera."""
    return rrb.Spatial3DView(
        origin=str(WORLD),
        contents=[SPLATS_ENTITY, *([CANDIDATES_ENTITY] if candidates else []), f"{WORLD}/{camera}", f"{WORLD}/{camera}/pinhole"],  # not its images: they would cover the splats
        name="Gaussian scene",
        background=(0, 0, 0),  # what the splats are trained on: they are not fully opaque
        eye_controls=eye_controls_from_pose(position=(0.0, 0.0, -distance), look_target=(0.0, 0.0, 1.0), eye_up=(0.0, -1.0, 0.0)),
        line_grid=False,
    )


def painting_blueprint() -> rrb.Blueprint:
    """While FLUX paints the border: the diffusion, step by step, beside the photo."""
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(_picture("/photo", "Photo"), _picture("/border/holes", "To paint (pink)")),
            rrb.Vertical(
                rrb.Horizontal(_picture("/border/noisy", "FLUX: what it holds (noise)"), _picture("/border/prediction", "FLUX: where it is heading")),
                rrb.Horizontal(
                    _picture("/border/change", "Change since the last step"),
                    rrb.TimeSeriesView(origin="/border/noise_level", name="Noise left"),
                    rrb.TimeSeriesView(origin="/border/mean_change", name="Mean change (grey levels)"),
                ),
                row_shares=[3, 2],
            ),
            column_shares=[1, 4],
        ),
        collapse_panels=True,
    )


def first_splats_blueprint(distance: float) -> rrb.Blueprint:
    """While the first splats train: the scene, the depth they come from, and their render."""
    return rrb.Blueprint(
        rrb.Horizontal(
            _scene_view("start", distance),
            rrb.Vertical(
                _picture(f"{WORLD}/start/pinhole/depth", "Depth (MoGe)"),
                _picture("/start/training", "Splats in training"),
                rrb.TimeSeriesView(origin=LOSS_ENTITY, name="Training loss"),
            ),
            column_shares=[2, 1],
        ),
        collapse_panels=True,
    )


def filling_blueprint(distance: float) -> rrb.Blueprint:
    """While holes are filled: the growing scene with the candidate cameras, and every step for the view being filled."""
    return rrb.Blueprint(
        rrb.Horizontal(
            _scene_view("view", distance, candidates=True),
            rrb.Vertical(
                rrb.Horizontal(_picture("/view/holes", "New view, holes in pink"), _picture(f"{WORLD}/view/pinhole/depth", "Its depth")),
                rrb.Horizontal(_picture("/view/noisy", "FLUX: what it holds"), _picture("/view/prediction", "FLUX: where it is heading")),
                rrb.Horizontal(_picture("/view/training", "Its splats in training"), rrb.TimeSeriesView(origin=LOSS_ENTITY, name="Training loss")),
            ),
            column_shares=[1, 1],
        ),
        collapse_panels=True,
    )


def finished_blueprint(stage: Stage, distance: float) -> rrb.Blueprint:
    """The finished scene beside the photo and the camera flight, with the clock set to loop over the flight."""
    pictures: list[rrb.Spatial2DView] = [_picture("/photo", "Photo")]
    if stage != "no-outpaint":
        pictures.append(_picture("/outpainted", "Outpainted"))
    pictures.append(_picture(f"{WORLD}/flight/pinhole/rgb", "Flight through the scene"))
    return rrb.Blueprint(
        rrb.Horizontal(_scene_view("flight", distance), rrb.Vertical(*pictures), column_shares=[3, 1]),
        rrb.TimePanel(
            timeline=FLIGHT_TIMELINE,
            state="collapsed",
            loop_mode="Selection",
            time_selection=rrb.components.AbsoluteTimeRange(0, round((FLIGHT_FRAMES - 1) / FLIGHT_FPS * 1e9)),
        ),
        collapse_panels=True,
    )


class SingleImagePipeline:
    """Runs one :class:`SceneConfig`; loads its models at the start of the run and holds them for that run only."""

    def __init__(self, config: SceneConfig, on_progress: Progress = print, check_stop: CheckStop = lambda: None) -> None:
        self.config: SceneConfig = config
        self.on_progress: Progress = on_progress
        self.check_stop: CheckStop = check_stop
        self.scene: Gaussian_Scene = Gaussian_Scene()
        self.seconds: dict[str, float] = {}
        self.started: float = timer()

    @contextmanager
    def _timed(self, stage: str, message: str | None = None) -> Iterator[None]:
        """Report ``message`` (by default the stage's name) and add the wall time to the stage's :attr:`seconds`."""
        self.check_stop()
        self.on_progress(message or stage)
        start: float = timer()
        yield
        self.seconds[stage] = self.seconds.get(stage, 0.0) + timer() - start

    def _now(self) -> float:
        """Move the recording's clock to this moment, and return it."""
        elapsed: float = timer() - self.started
        rr.set_time(ELAPSED_TIMELINE, duration=elapsed)
        return elapsed

    def __call__(self) -> SceneResult:
        with SplatRecorder(SPLATS_ENTITY) as self.recorder:  # leaving early, by Stop or an error, drops what it still encodes
            return self._run()

    def _run(self) -> SceneResult:
        photo: Image.Image = process_image(load_photo(self.config.image_path), max_dimension=self.config.max_resolution)
        self.started = timer()
        rr.log("/", rr.ViewCoordinates.RDF, static=True)
        log_image("/photo", np.array(photo), static=True)
        if self.config.stage != "no-outpaint":
            rr.send_blueprint(painting_blueprint())
        with self._timed("Loading models"):
            if self.config.stage != "no-outpaint":
                self.flux: FluxInpainting = FluxInpainting(self.config.flux)
            self.predictor: BaseRelativePredictor = MoGeV1Predictor(device="cuda")
        self._initialize(photo)
        num_filled: int = self._coarse() if self.config.stage == "coarse" else 0
        self.config.output_dir.mkdir(exist_ok=True, parents=True)
        ply: Path = self.config.output_dir / "scene.ply"
        sog: Path = self.config.output_dir / "scene.sog"
        splats: StoredSplats = self.scene.stored()
        self.recorder.log(splats, {ELAPSED_TIMELINE: self._now(), FLIGHT_TIMELINE: 0.0}, sog=sog)
        with self._timed("Flying through the scene"):
            self._fly()
        with self._timed("Saving the splats"):
            save_ply(splats, ply)
            self.recorder.finish(self.check_stop)
        rr.send_blueprint(finished_blueprint(self.config.stage, self.distance))
        return SceneResult(ply=ply, sog=sog, num_splats=len(splats), num_filled=num_filled, seconds=self.seconds)

    def _inpaint(self, part: Part, stage: str, message: str, rgb: UInt8[ndarray, "h w 3"], mask: Bool[ndarray, "h w"]) -> UInt8[ndarray, "h w 3"]:
        """Fill ``mask`` with FLUX, reporting and showing every denoising step. The border's layout also shows what each step changed."""
        self._now()
        shown: UInt8[ndarray, "h w 3"] = rgb.copy()
        shown[mask] = HOLE_RGB
        log_preview(f"/{part}/holes", shown)

        last: UInt8[ndarray, "h w 3"] | None = None

        def on_step(state: DenoisingStep) -> None:
            nonlocal last
            self.check_stop()
            self._now()
            log_preview(f"/{part}/noisy", state.noisy)
            if state.prediction is not None:
                log_preview(f"/{part}/prediction", state.prediction)
            if part == "border":
                rr.log(f"/{part}/noise_level", rr.Scalars(state.noise_level))
                if last is not None and state.prediction is not None:
                    change, mean_change = change_map(last, state.prediction)
                    log_preview(f"/{part}/change", change)
                    rr.log(f"/{part}/mean_change", rr.Scalars(mean_change))
                last = state.prediction
            self.on_progress(f"{message}: step {state.step}/{self.config.flux.num_steps}")

        with self._timed(stage, message):
            painted: UInt8[ndarray, "h w 3"] = self.flux(rgb, mask, on_step)
        self._now()
        log_preview(f"/{part}/prediction", painted)
        return painted

    def _predict_depth(self, rgb: UInt8[ndarray, "h w 3"]) -> tuple[Float32[ndarray, "h w"], Float32[ndarray, "3 3"]]:
        """Depth without holes, and the intrinsics MoGe estimates."""
        with self._timed("Predicting depth"):
            prediction: RelativeDepthPrediction = self.predictor(rgb=rgb, K_33=None)
        if prediction.confidence is None:
            raise ValueError("VistaDream requires MoGe (the only relative predictor with a validity mask)")
        return fill_backdrop(prediction.depth, prediction.confidence > 0), prediction.K_33

    def _train(self, part: Part, iters: int) -> None:
        """Fit the newest frames' splats and show them: in 3D as soon as they exist, then their render as it sharpens."""
        self.recorder.log(self.scene.stored(), {ELAPSED_TIMELINE: self._now()})
        camera: Camera = self.scene.frames[-1].camera

        def on_iteration(iteration: int, loss: Float[torch.Tensor, ""]) -> None:
            self.check_stop()
            if iteration % 10 != 0:
                return
            self._now()
            rr.log(LOSS_ENTITY, rr.Scalars(float(loss)))
            if iteration % 20 == 0:
                log_preview(f"/{part}/training", render_rgb(self.scene.activated(), camera))

        with self._timed("Training splats"):
            fit(self.scene, iters, on_iteration)

    def _initialize(self, photo: Image.Image) -> None:
        """Splats from the photo and, unless the stage is ``no-outpaint``, from a border painted around it."""
        photo_rgb: UInt8[ndarray, "h w 3"] = np.array(photo)
        height, width, _ = photo_rgb.shape
        canvas: Bordered = add_border(photo_rgb, 0.0 if self.config.stage == "no-outpaint" else self.config.expansion_percent / 2.0)
        canvas_rgb: UInt8[ndarray, "ch cw 3"] = canvas.rgb
        if self.config.stage != "no-outpaint":
            canvas_rgb = self._inpaint("border", "Outpainting", "Outpainting", canvas.rgb, canvas.border)
            log_image("/outpainted", canvas_rgb, static=True)

        # One depth map covers both frames; the photo's part is a crop of it.
        depth, K_33 = self._predict_depth(canvas_rgb)
        edges: Bool[ndarray, "ch cw"] = depth_edges(depth)
        identity: Float64[ndarray, "4 4"] = np.eye(4)
        if self.config.stage != "no-outpaint":
            outpaint_frame: Frame = Frame(
                camera=Camera(H=canvas_rgb.shape[0], W=canvas_rgb.shape[1], intrinsic=K_33, cam_T_world=identity),
                rgb=canvas_rgb.astype(np.float32) / 255.0,
                dpt=depth,
                inpaint=canvas.border,
                inpaint_wo_edge=canvas.border & ~edges,
            )
            self.scene.add_trainable_frame(outpaint_frame)

        crop: tuple[slice, slice] = (slice(canvas.top, canvas.top + height), slice(canvas.left, canvas.left + width))
        photo_K_33: Float32[ndarray, "3 3"] = K_33.copy()
        photo_K_33[:2, 2] -= canvas.left, canvas.top
        photo_frame: Frame = Frame(
            camera=Camera(H=height, W=width, intrinsic=photo_K_33, cam_T_world=identity),
            rgb=photo_rgb.astype(np.float32) / 255.0,
            dpt=depth[crop],
            # Training supervises a frame where `inpaint` is true: the whole photo here, only the border above.
            inpaint=np.ones((height, width), dtype=np.bool_),
            inpaint_wo_edge=~edges[crop],
        )
        self.scene.add_trainable_frame(photo_frame)
        self.photo_frame: Frame = photo_frame
        self.distance: float = viewing_distance(photo_frame)
        self.frustum: float = 0.1 * float(np.median(depth))
        rr.send_blueprint(first_splats_blueprint(self.distance))
        self._now()
        log_camera("start", self.scene.frames[0].camera, self.frustum)
        log_depth("start", depth)
        self._train("start", iters=100)

    def _coarse(self) -> int:
        """Fill the scene's holes, one rendered view at a time; returns the number of filled views."""
        candidates: Float[ndarray, "n_poses 4 4"] = generate_trajectory(self.scene, nframes=self.config.n_frames * 10)
        used: list[int] = []
        rr.send_blueprint(filling_blueprint(self.distance))
        while len(self.scene.frames) < self.config.n_frames:
            with self._timed("Looking for holes"):
                frame: Frame | None = self._next_frame(candidates, used)
            if frame is None:
                self.on_progress("No hole left that is worth filling")
                break
            self._fill(frame, len(self.scene.frames) + 1)
            self.scene.add_trainable_frame(frame)
            self._train("view", iters=500)
        return len(used)

    def _next_frame(self, candidates: Float[ndarray, "n_poses 4 4"], used: list[int]) -> Frame | None:
        """The unused candidate view with the largest holes between 5 % and 25 % of its area; None when there is none.

        Its index goes into ``used``, which also rules out its neighbours.
        """
        splats: Activated = self.scene.activated()
        ratios: Float64[ndarray, "n_poses"] = np.zeros(len(candidates))
        best: Frame | None = None
        chosen: int | None = None
        for index, cam_T_world in enumerate(candidates):
            self.check_stop()
            if any(abs(index - other) <= 1 for other in used):
                continue
            frame: Frame = render_frame(splats, search_camera(self.scene.frames[0].camera, cam_T_world))
            ratio: float = float(np.mean(frame.inpaint))
            if ratio > 0.25:
                continue
            if ratio >= 0.05 and ratio > ratios.max():
                best, chosen = frame, index
            ratios[index] = ratio
        self._now()
        centers: Float[ndarray, "n_poses 3"] = np.linalg.inv(candidates)[:, :3, 3]
        rr.log(CANDIDATES_ENTITY, rr.Points3D(centers, colors=candidate_colors(ratios, chosen), radii=rr.Radius.ui_points(4.0)))
        if chosen is not None:
            used.append(chosen)
        return best

    def _fill(self, frame: Frame, number: int) -> None:
        """Paint a rendered view's holes and give them depth that joins the scene's."""
        self._now()
        log_camera("view", frame.camera, self.frustum)
        log_depth("view", frame.dpt)
        rendered: UInt8[ndarray, "h w 3"] = (frame.rgb.clip(0.0, 1.0) * 255).astype(np.uint8)
        painted: UInt8[ndarray, "h w 3"] = self._inpaint("view", "Filling holes", f"Filling view {number}", rendered, frame.inpaint)
        frame.rgb = painted.astype(np.float32) / 255.0
        frame.dpt = join_depth(rendered=frame.dpt, predicted=self._predict_depth(painted)[0], holes=frame.inpaint)
        frame.inpaint_wo_edge = frame.inpaint & ~depth_edges(frame.dpt)
        self._now()
        log_depth("view", frame.dpt)

    def _fly(self) -> None:
        """Log a camera flight through the finished scene, rendered at the photo's size, on the flight's own clock."""
        photo: Camera = self.photo_frame.camera
        splats: Activated = self.scene.activated()
        for index, cam_T_world in enumerate(generate_trajectory(self.scene, nframes=FLIGHT_FRAMES)):
            self.check_stop()
            if index % 30 == 0:
                self.on_progress(f"Flying through the scene: {index}/{FLIGHT_FRAMES}")
            self._now()
            rr.set_time(FLIGHT_TIMELINE, duration=index / FLIGHT_FPS)
            camera: Camera = replace(photo, cam_T_world=cam_T_world)
            log_camera("flight", camera, self.frustum)
            log_image(f"{WORLD}/flight/pinhole/rgb", render_rgb(splats, camera))


def free_gpu() -> None:
    """Collect dropped models and return their GPU memory."""
    gc.collect()
    torch.cuda.empty_cache()


def main(config: SingleImageConfig) -> None:
    """Build the scene and print its stage times."""
    result: SceneResult = SingleImagePipeline(config)()
    for stage, seconds in result.seconds.items():
        print(f"{seconds:7.1f} s  {stage}")
    print(f"{sum(result.seconds.values()):7.1f} s  total: {result.num_splats:,} splats in {result.ply}")
