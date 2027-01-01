"""Generated views of the room: ViewNeXt's pictures on a closed loop through the input cameras, for the room only, never for the people.

StudioRecon trains its room on such views from another model. The generator sees one moment, the first frame of every input
camera with the people in it, a caption, and the cameras of the loop (``view_path``). It does not quite follow them, so
``view_poses`` finds the cameras that the views were really made with; the layer keeps both.

ViewNeXt runs as one process in its own environment (``viewnext_manifest``) and leaves its answer in the scene folder. An answer
that exists is used again, whatever loop it was asked for, when it was made from the same input cameras and caption. One process
can answer the requests of many scene folders (``render_generated_rooms``). Photos of any shape go in and views of that shape come out
(``canvas``).
"""

import os
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import rerun as rr
import torch
from jaxtyping import Bool, Float64, UInt8
from numpy import ndarray
from open4dgs.catalog_clip import MultiViewClip
from open4dgs.selfcap_clip import rigid_from_columns
from PIL import Image
from posekit.apis.people_masks import PEOPLE_MASK_ANNOTATION, MaskOptions, PeopleMasker
from posekit.multiview_people.layer import LAYER as PEOPLE_MASKS_LAYER
from serde.json import from_json
from simplecv.catalog_layers import LocalSegment, atomic_recording
from simplecv.run_record import RunStart, start_run, write_run_record
from simplecv.segmentation_media import decode_segmentation_png, encode_segmentation_png, log_encoded_segmentation_images
from simplecv.video_io import open_decoder
from viewnext_rerun.client import read_request, save_request
from viewnext_rerun.records import CameraInput, CamerasPayload, CameraTargets, RenderSummary, TargetPath
from viewnext_rerun.studio import FPS, StudioRequest

from studiorecon.canvas import Canvas, fit_canvas
from studiorecon.clip import HALF_PIXEL, clip_frames, layer_file, read_clip, serve_clip
from studiorecon.contract import GENERATED_ROOM_LAYER, PRED_ROOT
from studiorecon.masks import read_people_masks
from studiorecon.view_path import CameraPath, camera_loop
from studiorecon.view_poses import FittedCameras, fit_cameras

MANIFEST_VARIABLE: str = "VIEWNEXT_MANIFEST"
"""Environment variable with the path of a ``pixi.toml`` that has the environment ``viewnext-rerun`` and its task ``viewnext-oneshot``."""
CHECKOUT_MANIFEST: Path = Path(__file__).parents[3] / "pixi.toml"
"""The repository's own manifest, when this package runs from a checkout."""
VIEW_TIMELINE: str = "view"
"""The timeline of the layer: the number of the view along the loop."""
CAMERA: str = f"{PRED_ROOT}/{GENERATED_ROOM_LAYER}/camera"
"""The camera that goes along the loop, as it was asked for."""
FITTED_CAMERA: str = f"{PRED_ROOT}/{GENERATED_ROOM_LAYER}/fitted_camera"
"""The camera that the view was really made with."""
MASK_BATCH: int = 16
"""Pictures per call of the people masker, which keeps every person's mask of a call on the GPU."""


@dataclass(frozen=True, slots=True)
class GeneratedRoom:
    """The views on a loop."""

    rgb: UInt8[ndarray, "n h w 3"]
    """As delivered but for the bars of the canvas, in the shape of the photos; ``canvas.Canvas.spoiled`` names the pixels not to use."""
    asked: CameraPath
    """The cameras that were asked for."""
    fitted: FittedCameras
    """The cameras that the views were made with, with the lenses of ``asked``."""
    people: Bool[ndarray, "n h w"]
    """Pixels of people, not grown."""


def view_request(clip: MultiViewClip, path: CameraPath) -> StudioRequest:
    """The first frame of every camera of a clip, and the cameras of a path, as ViewNeXt takes them: on one of its canvases."""
    canvas: Canvas = fit_canvas(clip.sizes[0])
    width, height = canvas.size_wh
    photos: list[UInt8[ndarray, "h w 3"]] = [canvas.paste(frames[0].numpy()) for frames in clip.frames]
    inputs: list[CameraInput] = [
        CameraInput(image=f"inputs/{c:02d}.png", name=name, c2w=clip.world_T_cam[c].double().tolist(), K=lens.tolist(), width=width, height=height)
        for c, (name, lens) in enumerate(zip(clip.camera_names, _input_lenses(clip, canvas), strict=True))
    ]
    lenses: Float64[ndarray, "n 3 3"] = canvas.canvas_from_view(path.K) + HALF_PIXEL
    targets = TargetPath(kind="views", width=width, height=height, c2w=path.world_T_cam.tolist(), K=lenses.tolist())
    return StudioRequest(
        images=[cv2.imencode(".png", photo[..., ::-1])[1].tobytes() for photo in photos],
        cameras=CamerasPayload(convention="OpenCV c2w; metres", fps=FPS, inputs=inputs, targets=CameraTargets(path=targets)),
        aspect_ratio=canvas.aspect,
    )


def _input_lenses(clip: MultiViewClip, canvas: Canvas) -> Float64[ndarray, "c 3 3"]:
    """The lenses of a clip on the canvas, counted from the picture's corner as ViewNeXt does."""
    return canvas.canvas_from_view(np.stack([canvas.view_from_photo(k) for k in clip.K.double().numpy()])) + HALF_PIXEL


def viewnext_manifest() -> Path:
    """The ``pixi.toml`` with ViewNeXt's environment: ``$VIEWNEXT_MANIFEST``, else that of the checkout this package runs from.

    Raises:
        FileNotFoundError: If there is no such file.
    """
    named: str | None = os.environ.get(MANIFEST_VARIABLE)
    manifest: Path = Path(named).expanduser().resolve() if named else CHECKOUT_MANIFEST
    if not manifest.is_file():
        found: str = f"{MANIFEST_VARIABLE}={named} is not a file" if named else "studiorecon does not run from a checkout of examples-monorepo"
        raise FileNotFoundError(
            f"ViewNeXt's pixi environment was not found: {found}. Set {MANIFEST_VARIABLE} to the path of the pixi.toml of a checkout of "
            f"https://github.com/rerun-io/examples-monorepo, e.g. {MANIFEST_VARIABLE}=/path/to/examples-monorepo/pixi.toml, or go without "
            "generated views (--no-generated-room)"
        )
    return manifest


def render_views(requests: Sequence[Path], caption: str, seed: int) -> None:
    """Have one ViewNeXt process answer saved requests in turn; each video and ``summary.json`` go into the request's folder.

    Raises:
        FileNotFoundError: If ViewNeXt's environment is not known (``viewnext_manifest``).
        CalledProcessError: If a render fails; the answers before it stay.
    """
    pixi: list[str] = ["pixi", "run", "--manifest-path", str(viewnext_manifest()), "-e", "viewnext-rerun", "--frozen"]
    folders: list[str] = [str(request.resolve()) for request in requests]
    subprocess.run([*pixi, "viewnext-oneshot", *folders, "--prompt", caption, "--mode", "video", "--resolution", "768p", "--seed", str(seed)], check=True)


def render_generated_rooms(folders: Sequence[Path], stands: Float64[ndarray, "m 3"], caption: str, seed: int) -> None:
    """Ask ViewNeXt for the views of several scene folders that have no answer yet, in one process: its models load once.

    The folders are windows of one recording or other scenes with the same stands and caption. ``build_generated_room`` then finds
    the answers. A call that is stopped or fails keeps the finished answers, and the next one goes on with the rest. Needs the
    clips and the GPU, and about 110 GB of RAM.

    Args:
        folders: Scene folders, each with its clip.
        stands: Positions of all cameras in the room (``view_path.camera_loop``).
        caption: What the room looks like.
        seed: Seed of the generator.
    """
    requests: list[Path] = []
    for folder in folders:
        answer: Path = _answer(folder)
        summary: Path = answer / "summary.json"
        if summary.exists() and from_json(RenderSummary, summary.read_text()).status == "COMPLETED":
            continue
        with serve_clip(folder, ()) as local:
            first: int = clip_frames(local)[0]
            clip: MultiViewClip = read_clip(local, (first, first + 1))
        save_request(answer, view_request(clip, camera_loop(clip, stands)))
        requests.append(answer)
    if requests:
        render_views(requests, caption, seed)


def _answer(folder: Path) -> Path:
    """Where a scene folder holds its request and ViewNeXt's answer."""
    return folder / GENERATED_ROOM_LAYER / "request_0"


def read_views(answer: Path, clip: MultiViewClip, caption: str) -> tuple[UInt8[ndarray, "n h w 3"], CameraPath]:
    """The views of an answered request, without the bars of the canvas, with the cameras that they were asked for.

    Raises:
        ValueError: If the answer was made from other input cameras than the clip's or with another caption, or if there are
            not as many pictures as cameras.
    """
    cameras: CamerasPayload = read_request(answer).cameras
    summary: RenderSummary = from_json(RenderSummary, (answer / "summary.json").read_text())
    canvas: Canvas = fit_canvas(clip.sizes[0])
    target: TargetPath = cameras.targets.path
    same: bool = (
        tuple(camera.name for camera in cameras.inputs) == clip.camera_names
        and (target.width, target.height) == canvas.size_wh
        and np.allclose([camera.c2w for camera in cameras.inputs], clip.world_T_cam, atol=1e-3)
        and np.allclose([camera.K for camera in cameras.inputs], _input_lenses(clip, canvas), rtol=0.0, atol=1.0)  # pixels
    )
    if not same or summary.prompt != caption:
        raise ValueError(f"{answer} was made from other input cameras or with another caption: delete it to render the views again")
    decoder = open_decoder(answer / "video.mp4", "cpu")
    rgb: UInt8[ndarray, "n canvas_h canvas_w 3"] = decoder.get_frames_in_range(0, len(decoder)).data.numpy()
    if rgb.shape[:3] != (len(target.c2w), target.height, target.width):
        raise ValueError(f"{answer} holds {len(rgb)} pictures of {rgb.shape[2]}x{rgb.shape[1]} for {len(target.c2w)} cameras")
    return canvas.crop(rgb), CameraPath(np.array(target.c2w), canvas.view_from_canvas(np.array(target.K) - HALF_PIXEL))


def find(rgb: UInt8[ndarray, "n h w 3"], options: MaskOptions) -> Bool[ndarray, "n h w"]:
    """What a prompt names in single pictures, by SAM 3: nothing is tracked. Needs the GPU."""
    masker = PeopleMasker(options, "cuda")
    return np.concatenate([masker(part.cuda()) for part in torch.from_numpy(rgb).split(MASK_BATCH)])


def build_generated_room(folder: Path, segment: str, stands: Float64[ndarray, "m 3"], caption: str, seed: int) -> None:
    """Render the views of a scene folder's room when they have no answer yet, find the people in them and their real cameras,
    and write the ``generated_room`` layer. Needs the GPU, the people masks and, for ViewNeXt, about 110 GB of RAM.

    Args:
        folder: The scene folder.
        segment: Its segment.
        stands: Positions of all cameras in the room (``view_path.camera_loop``).
        caption: What the room looks like.
        seed: Seed of the generator.
    """
    run: RunStart = start_run({"caption": caption, "seed": seed}, source=Path(__file__))
    render_generated_rooms([folder], stands, caption, seed)
    with serve_clip(folder, (PEOPLE_MASKS_LAYER,)) as local:
        first: int = clip_frames(local)[0]
        clip: MultiViewClip = read_clip(local, (first, first + 1))
        people_in_clip: Bool[ndarray, "c clip_h clip_w"] = np.concatenate([ids.numpy() > 0 for ids in read_people_masks(local, clip).ids])
    rgb, asked = read_views(_answer(folder), clip, caption)
    people: Bool[ndarray, "n h w"] = find(rgb, MaskOptions())
    ignored: Bool[ndarray, "n h w"] = people | fit_canvas(clip.sizes[0]).spoiled()
    fitted: FittedCameras = fit_cameras(rgb, ignored, asked.world_T_cam, asked.K, clip, people_in_clip)
    write_generated_room(layer_file(folder, GENERATED_ROOM_LAYER, segment), segment, GeneratedRoom(rgb, asked, fitted, people), run)


def write_generated_room(path: Path, segment: str, views: GeneratedRoom, run: RunStart) -> None:
    """The layer: on the timeline ``view`` the asked camera with its lossless picture and people mask, the fitted camera with
    what the fit says of it, and the run record."""
    size_wh: tuple[int, int] = (views.rgb.shape[2], views.rgb.shape[1])
    with atomic_recording(path, application_id="studiorecon", recording_id=segment, send_properties=False) as recording:
        recording.log(f"{CAMERA}/pinhole/people", PEOPLE_MASK_ANNOTATION, static=True)
        for view, (rgb, pose, K) in enumerate(zip(views.rgb, views.asked.world_T_cam, views.asked.K, strict=True)):
            recording.set_time(VIEW_TIMELINE, sequence=view)
            recording.log(CAMERA, rr.Transform3D(translation=pose[:3, 3], mat3x3=pose[:3, :3]))
            recording.log(f"{CAMERA}/pinhole", rr.Pinhole(image_from_camera=K, resolution=size_wh, camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=0.3))
            png: bytes = cv2.imencode(".png", rgb[..., ::-1])[1].tobytes()
            recording.log(f"{CAMERA}/pinhole/image", rr.EncodedImage(contents=png, media_type="image/png"))
            fitted: Float64[ndarray, "4 4"] = views.fitted.world_T_cam[view]
            recording.log(FITTED_CAMERA, rr.Transform3D(translation=fitted[:3, 3], mat3x3=fitted[:3, :3]))
            recording.log(FITTED_CAMERA, rr.AnyValues(error_px=views.fitted.error_px[view], points=views.fitted.points[view]))
        masks: list[bytes] = [encode_segmentation_png(mask.astype(np.uint8)) for mask in views.people]
        log_encoded_segmentation_images(recording, f"{CAMERA}/pinhole/people", masks, indexes=[rr.TimeColumn(VIEW_TIMELINE, sequence=range(len(masks)))])
        write_run_record(recording, run.finish(GENERATED_ROOM_LAYER, segment))


def read_generated_room(local: LocalSegment) -> GeneratedRoom:
    """The ``generated_room`` layer of a served clip."""
    numbers: tuple[str, ...] = (f"{CAMERA}/pinhole:Pinhole:image_from_camera", f"{FITTED_CAMERA}:error_px", f"{FITTED_CAMERA}:points")
    images: tuple[str, ...] = (f"{CAMERA}/pinhole/image:EncodedImage:blob", f"{CAMERA}/pinhole/people:EncodedSegmentationImage:blob")
    view = local.dataset.filter_segments(local.segment).filter_contents([f"{CAMERA}/**", f"{FITTED_CAMERA}/**"])
    table: pa.Table = view.reader(index=VIEW_TIMELINE).to_arrow_table()
    lenses, errors, points = ([cell[0] for cell in table.column(name).to_pylist()] for name in numbers)
    # Through Arrow: a list of Python integers per picture would take gigabytes.
    pictures, masks = ([cell.values[0].values.to_numpy().tobytes() for cell in table.column(name)] for name in images)

    def poses(camera: str) -> Float64[ndarray, "n 4 4"]:
        turns, places = (np.array(table.column(f"{camera}:Transform3D:{part}").to_pylist(), dtype=np.float64)[:, 0] for part in ("mat3x3", "translation"))
        return np.stack([rigid_from_columns(turn, place) for turn, place in zip(turns, places, strict=True)])

    return GeneratedRoom(
        rgb=np.stack([np.asarray(Image.open(BytesIO(png))) for png in pictures]),
        asked=CameraPath(poses(CAMERA), np.array(lenses, dtype=np.float64).reshape(-1, 3, 3).swapaxes(1, 2)),
        fitted=FittedCameras(poses(FITTED_CAMERA), np.array(errors, dtype=np.float64), np.array(points, dtype=np.int64)),
        people=np.stack([decode_segmentation_png(png) > 0 for png in masks]),
    )
