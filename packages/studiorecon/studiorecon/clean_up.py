"""Clean pictures of the room alone with ArtiFixer 1.3B, a video model that repairs renders of still scenes.

It gets renders along a moving path, their opacity (thin places start from noise), real pictures as references, all the
cameras and a caption. People never go through it: they move, and they are drawn over the clean room afterwards.
The upstream code is ``recipes/artifixer-src``; the settings are upstream's defaults.
"""

import functools
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from dataforge.interpolation import slerp
from einops import rearrange
from huggingface_hub import hf_hub_download, snapshot_download
from jaxtyping import BFloat16, Float32, Float64, Int64, UInt8
from monopriors.models.rig_depth import unit_rays
from numpy import ndarray
from open4dgs.catalog_clip import MultiViewClip
from open4dgs.properties import rrd_cells
from open4dgs.trigs_adapter import TrainedClip, camera_config
from posekit.multiview_people.layer import LAYER as PEOPLE_MASKS_LAYER
from rerun import AnyValues, EncodedImage
from rerun.chunk import RrdReader
from scipy.spatial.transform import Rotation
from simplecv.camera_parameters import Extrinsics, Intrinsics, PinholeParameters
from simplecv.catalog_layers import atomic_recording
from simplecv.run_record import RunStart, start_run, write_run_record
from torch import Tensor

from studiorecon.clip import HALF_PIXEL, ViewCamera, clip_frames, layer_file, read_clip, serve_clip
from studiorecon.contract import CLEAN_ROOM_LAYER
from studiorecon.masks import ClipPeople, read_people_masks
from studiorecon.room import RoomConfig, make_plates, plate_entity, room_clip

ARTIFIXER: tuple[str, str] = ("nvidia/ArtiFixer", "f96352ad72c84a628d5844b6543e94ae8c4479b3")
"""Hub repository and commit of the model's weights."""
WAN: tuple[str, str] = ("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "0fad780a534b6463e45facd96134c9f345acfa5b")
"""The base model: its video encoder and the shape of its transformer."""
TEXT_ENCODER: tuple[str, str] = ("Wan-AI/Wan2.1-VACE-1.3B-diffusers", "ec4d2cb062b548996b179d493fdd05340de702a1")
"""The base model's text encoder as a 16-bit copy (11 GB; ``WAN`` holds it in 32 bits)."""
SCALE: float = 0.01
"""Upstream's length unit per metre."""
SEED: int = 42
BLOCK: int = 7
"""Latent pictures that the model makes at once. A latent picture holds 4 pictures, the very first one a single picture."""
MEMORY: int = 21
"""Latent pictures that the model looks back at, the first ``BLOCK`` always among them."""
PATH_VIEWS: int = 25
"""Views on the way to a still camera: they fill one block."""


@dataclass(frozen=True, slots=True)
class CameraConditions:
    """Cameras as ArtiFixer takes them: OpenGL axes, ``SCALE``, relative to the first picture's camera."""

    cam_T_first: Float32[Tensor, "latents 4 4"]
    """One mean camera per latent picture."""
    lenses: Float32[Tensor, "latents 3 3"]
    """In parts of the picture's width and height, the middle of the picture at 0."""
    rays: Float32[Tensor, "latents h w 6"]
    """Moment and direction of every pixel's ray."""
    reference_T_first: Float32[Tensor, "references 4 4"]
    reference_lenses: Float32[Tensor, "references 3 3"]


def camera_conditions(
    K: Float32[Tensor, "n 3 3"],
    world_T_cam: Float32[Tensor, "n 4 4"],
    reference_K: Float32[Tensor, "references 3 3"],
    world_T_reference: Float32[Tensor, "references 4 4"],
    size_wh: tuple[int, int],
) -> CameraConditions:
    """Convert our cameras (OpenCV axes, metres, pixel centres at integers); ``n`` is one more than a multiple of 4."""
    width, height = size_wh
    first_T_world: Float64[Tensor, "4 4"] = torch.linalg.inv(world_T_cam[0].double())

    def relative(world_T_view: Float32[Tensor, "views 4 4"]) -> Float64[Tensor, "views 4 4"]:
        flip: Float64[Tensor, "4 4"] = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.float64))
        first_T_view: Float64[Tensor, "views 4 4"] = flip @ first_T_world @ world_T_view.double() @ flip
        first_T_view[:, :3, 3] *= SCALE
        return first_T_view

    def normalized(lens: Float64[Tensor, "views 3 3"]) -> Float32[Tensor, "views 3 3"]:
        middle: Float64[Tensor, "3 3"] = torch.tensor([[0.0, 0.0, width / 2], [0.0, 0.0, height / 2], [0.0, 0.0, 0.0]], dtype=torch.float64)
        return ((lens - middle) / torch.tensor([[width], [height], [1.0]], dtype=torch.float64)).float()

    raster_K: Float64[Tensor, "n 3 3"] = K.double() + torch.from_numpy(HALF_PIXEL)
    poses: Float64[Tensor, "n 4 4"] = relative(world_T_cam)
    mean_poses: list[Float64[Tensor, "4 4"]] = [poses[0]]
    for group in poses[1:].split(4):
        mean: Float64[Tensor, "4 4"] = group.mean(dim=0)
        mean[:3, :3] = torch.from_numpy(Rotation.from_matrix(group[:, :3, :3].numpy()).mean().as_matrix())
        mean_poses.append(mean)
    first_T_cam: Float64[Tensor, "latents 4 4"] = torch.stack(mean_poses)
    lenses: Float64[Tensor, "latents 3 3"] = torch.stack([raster_K[0], *(group.mean(dim=0) for group in raster_K[1:].split(4))])

    axes = Extrinsics(world_R_cam=np.eye(3), world_t_cam=np.zeros(3))
    rays: list[Float32[Tensor, "h w 6"]] = []
    for pose, lens in zip(first_T_cam.float(), lenses.numpy(), strict=True):
        intrinsics = Intrinsics(camera_conventions="RDF", k_matrix=lens, width=width, height=height)
        # OpenCV rays under an OpenGL pose: the model was trained with this mix.
        directions: Float32[Tensor, "h w 3"] = torch.from_numpy(unit_rays(PinholeParameters("view", axes, intrinsics))) @ pose[:3, :3].T
        rays.append(torch.cat([torch.linalg.cross(pose[:3, 3].expand_as(directions), directions), directions], dim=-1))
    return CameraConditions(
        cam_T_first=torch.linalg.inv(first_T_cam).float(),
        lenses=normalized(lenses),
        rays=torch.stack(rays),
        reference_T_first=torch.linalg.inv(relative(world_T_reference)).float(),
        reference_lenses=normalized(reference_K.double() + torch.from_numpy(HALF_PIXEL)),
    )


@functools.lru_cache(maxsize=1)
def encode_caption(caption: str) -> BFloat16[Tensor, "512 4096"]:
    """The caption for the model, zeros behind its end. Runs on the CPU, needs 12 GB of RAM, and leaves nothing loaded."""
    from diffusers.pipelines.wan.pipeline_wan import prompt_clean
    from transformers import AutoTokenizer, UMT5EncoderModel

    folder: str = snapshot_download(TEXT_ENCODER[0], revision=TEXT_ENCODER[1], allow_patterns=["text_encoder/*", "tokenizer/*"])
    tokens = AutoTokenizer.from_pretrained(folder, subfolder="tokenizer")(  # pyrefly: ignore[not-callable]
        prompt_clean(caption), padding="max_length", max_length=512, truncation=True, return_tensors="pt"
    )
    encoder = UMT5EncoderModel.from_pretrained(folder, subfolder="text_encoder", dtype=torch.bfloat16)
    with torch.inference_mode():
        return encoder(tokens.input_ids, tokens.attention_mask).last_hidden_state[0] * tokens.attention_mask[0, :, None]


@functools.cache
def load_pipeline():  # no return type: beartype could not resolve it, for upstream is imported here only
    """ArtiFixer (an ``ArtifixerKvCachePipeline``) on the GPU in 16 bits, 4 GB; it stays loaded for the next camera."""
    from diffusers import AutoencoderKLWan, WanTransformer3DModel
    from model_training.pipeline.kv_cache_pipeline import ArtifixerKvCachePipeline

    folder: Path = Path(snapshot_download(WAN[0], revision=WAN[1], allow_patterns=["vae/*", "transformer/config.json"]))
    weights: str = hf_hub_download(ARTIFIXER[0], "artifixer-1.3b.pt", revision=ARTIFIXER[1])
    # pyrefly takes diffusers' decorated class methods for None.
    vae = AutoencoderKLWan.from_pretrained(folder, subfolder="vae", torch_dtype=torch.bfloat16)
    shape = WanTransformer3DModel.load_config(folder / "transformer")  # pyrefly: ignore[not-callable]
    pipeline = ArtifixerKvCachePipeline(
        vae=vae.to("cuda"),  # pyrefly: ignore[missing-attribute]
        transformer=WanTransformer3DModel.from_config(shape),  # pyrefly: ignore[bad-argument-type]
        tokenizer=None,
        text_encoder=None,
        frames_per_block=BLOCK,
        local_attn_size=MEMORY,
        sink_size=BLOCK,
        gradient_checkpointing=False,
        checkpoint_every_n_blocks=1,
    ).to(torch.bfloat16)
    pipeline.transformer.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True, mmap=True))
    return pipeline.to("cuda").eval()


def clean_pictures(
    pictures: UInt8[Tensor, "n h w 3"],
    opacity: Float32[Tensor, "n h w"],
    K: Float32[Tensor, "n 3 3"],
    world_T_cam: Float32[Tensor, "n 4 4"],
    references: MultiViewClip,
    caption: str,
) -> UInt8[Tensor, "n h w 3"]:
    """Clean pictures of the room alone along a moving path.

    Args:
        pictures: Renders in the order of the path, over black.
        opacity: Their opacity: where it is low the model invents.
        K: Their lenses, pixel centres at integers.
        world_T_cam: Their poses, OpenCV axes, metres.
        references: Real pictures of the room, the first frame of each camera, of the renders' size.
        caption: What the scene shows.

    Returns:
        The cleaned pictures, same order, size and cameras.
    """
    prompt: BFloat16[Tensor, "512 4096"] = encode_caption(caption)
    pipeline = load_pipeline()
    count, height, width = opacity.shape
    # Whole blocks of 4 * BLOCK pictures, the first one 3 short: repeat the last view.
    blocks: int = -(-(count + 3) // (4 * BLOCK))
    order: Int64[Tensor, " padded"] = torch.arange(blocks * 4 * BLOCK - 3).clamp(max=count - 1)
    right, bottom = -width % 16, -height % 16

    def colours(images: UInt8[Tensor, "views h w 3"]) -> Float32[Tensor, "1 views 3 h2 w2"]:
        return F.pad(rearrange(images, "n h w c -> n c h w").float() / 255.0, (0, right, 0, bottom), mode="replicate")[None]

    cameras: CameraConditions = camera_conditions(K[order], world_T_cam[order], references.K, references.world_T_cam, (width + right, height + bottom))
    # Memory for the latent pictures that exist, not for MEMORY of them: 9 GB less for one block.
    pipeline.local_attn_size = min(MEMORY, blocks * BLOCK)
    torch.manual_seed(SEED)
    latents: Tensor = pipeline.denoise_to_latents(
        rendered_rgb=colours(pictures[order]),
        rendered_opacity=F.pad(opacity[order], (0, right, 0, bottom), mode="replicate")[None].to(torch.bfloat16),
        neighbors=colours(torch.stack([frames[0] for frames in references.frames])),
        camera_rays=cameras.rays[None].to(torch.bfloat16),
        w2cs=cameras.cam_T_first[None],
        neighbor_w2cs=cameras.reference_T_first[None],
        Ks=cameras.lenses[None],
        neighbor_Ks=cameras.reference_lenses[None],
        prompt=prompt[None],
        max_neighbors_per_encode=1,
    )
    cleaned: Tensor = pipeline.decode_latents_to_video(latents)[0, :count, :, :height, :width]
    pictures = rearrange((cleaned.float() * 255.0).round().to(torch.uint8), "n c h w -> n h w c").cpu()
    # Now, not later: a small tensor in one of these large cached blocks would keep all of it from the next model.
    del cleaned, latents
    torch.cuda.empty_cache()
    return pictures


def path_to_camera(
    K: Float32[Tensor, "2 3 3"], world_T_cam: Float32[Tensor, "2 4 4"]
) -> tuple[Float32[Tensor, "views 3 3"], Float32[Tensor, "views 4 4"]]:
    """Lenses and poses of ``PATH_VIEWS`` views from the first camera to the second: straight line, even turn, slow at both ends."""
    share: Float64[ndarray, " views"] = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, PATH_VIEWS))
    along: Float32[Tensor, "views 1 1"] = torch.from_numpy(share).float()[:, None, None]
    poses: Float32[Tensor, "views 4 4"] = torch.lerp(world_T_cam[:1], world_T_cam[1:], along)
    turns: Rotation = Rotation.from_matrix(world_T_cam[:, :3, :3].double().numpy())
    poses[:, :3, :3] = torch.from_numpy(slerp(np.array([0.0, 1.0]), turns, share)).float()
    return torch.lerp(K[:1], K[1:], along), poses


def clean_view(
    room: TrainedClip, K: Float32[Tensor, "3 3"], world_T_cam: Float32[Tensor, "4 4"], references: MultiViewClip, caption: str
) -> UInt8[Tensor, "h w 3"]:
    """The clean room at one still camera. The model wants a moving one, so it comes from the nearest reference camera."""
    nearest: int = int(torch.linalg.norm(references.world_T_cam[:, :3, 3] - world_T_cam[:3, 3], dim=1).argmin())
    path: tuple[Tensor, Tensor] = path_to_camera(torch.stack([references.K[nearest], K]), torch.stack([references.world_T_cam[nearest], world_T_cam]))
    lenses, poses = path
    cameras = camera_config(poses, lenses + torch.from_numpy(HALF_PIXEL).float(), references.sizes[:1] * PATH_VIEWS, room.params["means"].device)
    renders: list[tuple[Tensor, Tensor]] = [room.render(cameras, view, 0) for view in range(PATH_VIEWS)]
    pictures: UInt8[Tensor, "views h w 3"] = torch.stack([(rgb * 255.0).round().to(torch.uint8).cpu() for rgb, _ in renders])
    opacity: Float32[Tensor, "views h w"] = torch.stack([alpha[..., 0].cpu() for _, alpha in renders])
    return clean_pictures(pictures, opacity, lenses, poses, references, caption)[-1]


def clean_up_references(folder: Path, device: torch.device) -> MultiViewClip:
    """The pictures of one moment that the clean-up gets from the input cameras: the plates, as the first frame of a clip."""
    with serve_clip(folder, (PEOPLE_MASKS_LAYER,)) as local:
        clip: MultiViewClip = read_clip(local, clip_frames(local))
        people: ClipPeople = read_people_masks(local, clip)
    return room_clip(clip, make_plates(clip, people, RoomConfig(), device))


def clean_rooms(room: Path, cameras: Sequence[ViewCamera], caption: str) -> dict[str, UInt8[Tensor, "h w 3"]]:
    """The cleaned picture of a room at every camera, by the camera's name. Needs the GPU for those that are not there yet.

    Each picture is a layer ``clean_room_<camera>`` in the scene folder of the room, whose plates are the references. It is used again
    while the room is not newer and the camera's lens and pose and the caption are the same.

    Args:
        room: The room's checkpoint, ``<scene folder>/room/<segment>.pt``.
        cameras: Cameras with the image size of the room's clip.
        caption: What the scene shows.
    """
    folder: Path = room.parents[1]
    clean: dict[str, UInt8[Tensor, "h w 3"]] = {}
    for camera in cameras:
        picture: UInt8[Tensor, "h w 3"] | None = _read_clean_room(room, camera, caption)
        if picture is not None:
            clean[camera.name] = picture
    missing: list[ViewCamera] = [camera for camera in cameras if camera.name not in clean]
    if not missing:
        return clean
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model: TrainedClip = TrainedClip.load(room, device)
    references: MultiViewClip = clean_up_references(folder, device)
    for camera in missing:
        layer: str = _clean_room_layer(camera)
        run: RunStart = start_run({"camera": camera, "caption": caption}, source=Path(__file__))
        picture = clean_view(model, torch.from_numpy(camera.lens).float(), torch.from_numpy(camera.pose).float(), references, caption)
        with atomic_recording(layer_file(folder, layer, room.stem), application_id="studiorecon", recording_id=room.stem, send_properties=False) as recording:
            png: bytes = cv2.imencode(".png", picture.numpy()[..., ::-1])[1].tobytes()
            recording.log(plate_entity(camera.name, "clean"), EncodedImage(contents=png, media_type="image/png"), static=True)
            recording.send_property(layer, AnyValues(image_from_camera=camera.lens.ravel(), world_T_cam=camera.pose.ravel(), caption=caption))
            write_run_record(recording, run.finish(layer, room.stem))
        clean[camera.name] = picture
    return clean


def _clean_room_layer(camera: ViewCamera) -> str:
    """One layer per camera, so that a camera more does not touch the others."""
    return f"{CLEAN_ROOM_LAYER}_{camera.name.replace('/', '_')}"


def _read_clean_room(room: Path, camera: ViewCamera, caption: str) -> UInt8[Tensor, "h w 3"] | None:
    """The cleaned picture that an earlier run left for this room, camera and caption."""
    layer: str = _clean_room_layer(camera)
    file: Path = layer_file(room.parents[1], layer, room.stem)
    if not file.exists() or file.stat().st_mtime < room.stat().st_mtime:
        return None
    reader = RrdReader(file)
    cells: dict[str, list] = rrd_cells(reader, layer)
    same: bool = (
        cells["caption"] == [caption]
        and np.allclose(cells["image_from_camera"], camera.lens.ravel(), rtol=0.0, atol=1e-3)
        and np.allclose(cells["world_T_cam"], camera.pose.ravel(), rtol=0.0, atol=1e-6)
    )
    if not same:
        return None
    (chunk,) = reader.stream().filter(content=plate_entity(camera.name, "clean")).to_chunks()
    blob: bytes = chunk.to_record_batch().column("EncodedImage:blob")[0].values[0].values.to_numpy().tobytes()
    return torch.from_numpy(cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR_RGB))
