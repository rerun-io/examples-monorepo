"""The stage ``held``: one long straight thing in a person's hand, such as a practice sword, over the frames of a clip.

The people's masks stop at the hand, because their tracker looks for people. SAM 3 finds the thing in single pictures (``room.STICKS``), together
with lines on the floor and the legs of tripods. What tells them apart is geometry: one rod per person and frame, from a hand, that lies on the
finds of all cameras at once. The rod becomes a body with one bone (``rod_body``), so that the people's trainer carries its splats too.

It holds on to one thing per person, straight and held in the same hand throughout."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import rerun as rr
import torch
from jaxtyping import Bool, Float32, Float64, Int64, UInt8
from numpy import ndarray
from open4dgs.catalog_clip import FRAME_TIMELINE, MultiViewClip
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from simplecv.catalog_layers import LocalSegment, atomic_recording
from simplecv.run_record import RunStart, start_run, write_run_record
from simplecv.segmentation_media import decode_segmentation_png, encode_segmentation_png, log_encoded_segmentation_images
from torch import Tensor

from studiorecon.body import Body, BoneMotion, bone_motion
from studiorecon.body_fit import read_bodies
from studiorecon.clip import clip_frames, read_clip, serve_clip
from studiorecon.contract import BODIES_LAYER, HELD_LAYER, PRED_ROOT, layer_file
from studiorecon.generated_room import find
from studiorecon.masks import MASKS_LAYER, ClipPeople, read_people_masks
from studiorecon.room import STICKS

HELD_ID: int = 100
"""A held thing is, to the trainer, a person with this number and the holder's."""
WRISTS, KNUCKLES = (20, 21), (28, 43)
"""Left and right, as bones of SMPL-X: the wrist, and the root of the middle finger."""
SOFT_PX: float = 4.0
"""A point this far from a find counts for a third."""
NEAR_PX: int = 9
"""A find this near to the rod belongs to it."""
DIRECTIONS: int = 3000
"""Directions tried in the search, about 4 degrees apart."""
MIN_SUPPORT: float = 0.45
"""Below this the person holds nothing. On Sword the right hands have 0.53 to 0.66; a free hand near a sword has up to 0.46."""
GUESS_M: tuple[float, float] = (0.15, 0.85)
"""Part of the rod, from the hand, that the first search looks at, before the length is known."""
RADIUS_M: float = 0.014
"""Half the width of the rod's skin, where its splats start."""


@dataclass(frozen=True, slots=True)
class Rod:
    """A straight thing in a person's hand, metres, world axes."""

    person: int
    """Who holds it."""
    places: Float64[ndarray, "frames 3"]
    """The hand on it."""
    ways: Float64[ndarray, "frames 3"]
    """Unit vectors from the hand to the tip."""
    back: float
    """Where it ends behind the hand, along ``ways``: negative."""
    tip: float


@dataclass(frozen=True, slots=True)
class _Eye:
    """One camera: how far every pixel is from a find, and where a person may hide the rod."""

    K: Float64[ndarray, "3 3"]
    world_T_cam: Float64[ndarray, "4 4"]
    far_px: Float32[ndarray, "frames h w"]
    people: Bool[ndarray, "frames h w"]

    def look(self, frame: int, points: Float64[ndarray, "*lines n 3"]) -> tuple[Float64[ndarray, "*lines n"], Bool[ndarray, "*lines n"]]:
        """How well each point lies on a find, 0 to 1, and whether the camera could tell."""
        height, width = self.far_px.shape[1:]
        cam: Float64[ndarray, "*lines n 3"] = (points - self.world_T_cam[:3, 3]) @ self.world_T_cam[:3, :3]
        depth: Float64[ndarray, "*lines n"] = cam[..., 2].clip(0.1)
        pixels: Float64[ndarray, "*lines n 2"] = (cam @ self.K.T)[..., :2] / depth[..., None]
        x, y = (np.rint(pixels[..., axis].clip(-9, 99_999)).astype(int) for axis in (0, 1))
        inside: Bool[ndarray, "*lines n"] = (cam[..., 2] > 0.1) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
        x, y = x.clip(0, width - 1), y.clip(0, height - 1)
        hit: Float64[ndarray, "*lines n"] = np.exp(-((self.far_px[frame, y, x].astype(np.float64) / SOFT_PX) ** 2)) * inside
        return hit, inside & (~self.people[frame, y, x] | (hit > 0.3))


def build_held(folder: Path, segment: str) -> None:
    """Find what the people of a scene folder hold and write the ``held`` layer; nobody holding anything is a layer too. Needs the GPU."""
    run: RunStart = start_run({"sticks": STICKS}, source=Path(__file__))
    with serve_clip(folder, (MASKS_LAYER, BODIES_LAYER)) as local:
        clip: MultiViewClip = read_clip(local, clip_frames(local))
        people: ClipPeople = read_people_masks(local, clip)
        bodies: tuple[Body, ...] = read_bodies(local, clip)
    finds: list[Bool[Tensor, "frames h w"]] = find_sticks(clip, people)
    anybody: list[Bool[Tensor, "frames h w"]] = [people.mask(camera) for camera in range(len(clip.frames))]
    rods: tuple[Rod, ...] = tuple(
        rod for body in bodies if body.present.all() and (rod := fit_rod(clip, finds, anybody, body.person, hands(body))) is not None
    )
    for rod in rods:
        print(f"person_{rod.person:02d} holds something that reaches {rod.tip:.2f} m before the hand and {-rod.back:.2f} m behind it")
    write_held(folder, segment, clip, rods, rod_masks(clip, finds, rods), run)


def find_sticks(clip: MultiViewClip, people: ClipPeople) -> list[Bool[Tensor, "frames h w"]]:
    """Long thin things in every picture, looked for on a cut around the people, where a blade has more pixels."""
    found: list[Bool[Tensor, "frames h w"]] = []
    for camera, frames in enumerate(clip.frames):
        height, width = frames.shape[1:3]
        mask: Bool[Tensor, "frames h w"] = torch.zeros(frames.shape[:3], dtype=torch.bool)
        where: Int64[Tensor, "n 2"] = torch.nonzero(people.mask(camera, people.people).any(dim=0))
        if len(where):
            margin: int = height // 5
            (top, left), (bottom, right) = (where.amin(dim=0) - margin).clamp(min=0).tolist(), (where.amax(dim=0) + margin).tolist()
            cut: tuple[slice, slice, slice] = (slice(None), slice(top, min(bottom, height)), slice(left, min(right, width)))
            mask[cut] = torch.from_numpy(find(frames[cut].cpu().contiguous().numpy(), STICKS))
        found.append(mask)
    return found


def hands(body: Body) -> tuple[Float64[ndarray, "frames 3"], Float64[ndarray, "frames 3"]]:
    """The middle of the left and of the right palm in every frame."""
    motion: BoneMotion = bone_motion(body.rest_joints, body.parents, body.poses, body.places)
    joints: Float64[ndarray, "frames bones 3"] = ((motion.rotations @ body.rest_joints[..., None]).squeeze(-1) + motion.shifts).double().numpy()
    left, right = (0.35 * joints[:, wrist] + 0.65 * joints[:, knuckle] for wrist, knuckle in zip(WRISTS, KNUCKLES, strict=True))
    return left, right


def fit_rod(
    clip: MultiViewClip,
    finds: Sequence[Bool[Tensor, "frames h w"]],
    people: Sequence[Bool[Tensor, "frames h w"]],
    person: int,
    palms: Sequence[Float64[ndarray, "frames 3"]],
) -> Rod | None:
    """The rod from one of the palms that lies best on the finds of all cameras; None when none does.

    Every frame tries all directions, and the best path through the frames is taken. That gives the length; the search is then done
    again with it, because a rod that goes on over a find behind its tip points wrongly in depth. Last, place and way are refined by small
    random changes, with a pull to the neighbouring frames."""
    eyes: list[_Eye] = [
        _Eye(
            K,
            pose,
            np.stack([_distance(image) for image in found.numpy()]),
            np.stack([cv2.dilate(image.astype(np.uint8), np.ones((5, 5))) > 0 for image in hidden.numpy()]),
        )
        for K, pose, found, hidden in zip(clip.K.double().numpy(), clip.world_T_cam.double().numpy(), finds, people, strict=True)
    ]
    sphere: Float64[ndarray, "ways 3"] = _sphere(DIRECTIONS)
    along: Float64[ndarray, " n"] = np.linspace(*GUESS_M, 15)
    tries: list[tuple[float, Float64[ndarray, "frames 3"], Float64[ndarray, "frames 3"]]] = []
    for palm in palms:
        ways, support = _best_path(eyes, palm, sphere, along, None)
        tries.append((support, palm, ways))
    support, palm, ways = max(tries, key=lambda item: item[0])
    if support < MIN_SUPPORT:
        return None
    back, tip = _ends(eyes, palm, ways)
    ways, _ = _best_path(eyes, palm, sphere, np.linspace(0.12, tip - 0.03, 18), tip)
    places, ways = _refined(eyes, palm, ways, tip)
    back, tip = _ends(eyes, places, ways)
    places, ways = _smoothed(places), _smoothed(ways)
    return Rod(person=person, places=places, ways=ways / np.linalg.norm(ways, axis=1, keepdims=True), back=back, tip=tip)


def _distance(found: Bool[ndarray, "h w"]) -> Float32[ndarray, "h w"]:
    return cv2.distanceTransform((~found).astype(np.uint8), cv2.DIST_L2, 3) if found.any() else np.full(found.shape, 999.0, dtype=np.float32)


def _sphere(count: int) -> Float64[ndarray, "ways 3"]:
    """Directions spread evenly (a Fibonacci spiral)."""
    step: Float64[ndarray, " ways"] = np.arange(count) + 0.5
    z: Float64[ndarray, " ways"] = 1.0 - 2.0 * step / count
    turn: Float64[ndarray, " ways"] = np.pi * (1.0 + 5.0**0.5) * step
    return np.stack([np.sqrt(1.0 - z**2) * np.cos(turn), np.sqrt(1.0 - z**2) * np.sin(turn), z], axis=-1)


def _score(
    eyes: list[_Eye], frame: int, places: Float64[ndarray, "#m 3"], ways: Float64[ndarray, "m 3"], along: Float64[ndarray, " n"], tip: float | None
) -> Float64[ndarray, " m"]:
    """Mean over the cameras of the share of the rod that lies on a find, less what does so beyond the tip. What a camera cannot tell pulls to 0."""
    total: Float64[ndarray, " m"] = np.zeros(len(ways))
    for eye in eyes:
        hit, known = eye.look(frame, places[:, None] + ways[:, None] * along[:, None])
        total += (hit * known).sum(axis=-1) / (known.sum(axis=-1) + 0.35 * len(along))
        if tip is not None:
            hit, known = eye.look(frame, places[:, None] + ways[:, None] * (tip + np.linspace(0.08, 0.32, 6))[:, None])
            total -= 0.5 * (hit * known).mean(axis=-1)
    return total / len(eyes)


def _best_path(
    eyes: list[_Eye], palm: Float64[ndarray, "frames 3"], sphere: Float64[ndarray, "ways 3"], along: Float64[ndarray, " n"], tip: float | None
) -> tuple[Float64[ndarray, "frames 3"], float]:
    """One direction per frame, which scores well and does not jump (Viterbi), and its mean score."""
    scores: Float64[ndarray, "frames ways"] = np.stack([_score(eyes, frame, palm[[frame]], sphere, along, tip) for frame in range(len(palm))])
    jump: Float64[ndarray, "ways ways"] = 0.06 * np.minimum(np.degrees(np.arccos(np.clip(sphere @ sphere.T, -1.0, 1.0))) / 20.0, 4.0) ** 2
    cost: Float64[ndarray, " ways"] = -scores[0]
    before: list[Int64[ndarray, " ways"]] = []
    for score in scores[1:]:
        reached: Float64[ndarray, "ways ways"] = cost[:, None] + jump
        before.append(reached.argmin(axis=0))
        cost = reached.min(axis=0) - score
    path: list[int] = [int(cost.argmin())]
    for came_from in reversed(before):
        path.append(int(came_from[path[-1]]))
    path.reverse()
    return sphere[path], float(scores[np.arange(len(palm)), path].mean())


def _ends(eyes: list[_Eye], places: Float64[ndarray, "frames 3"], ways: Float64[ndarray, "frames 3"]) -> tuple[float, float]:
    """Where the rod ends behind and before the hand: as far as more than half of what the cameras can tell lies on a find."""
    steps: Float64[ndarray, " n"] = np.arange(-0.6, 2.001, 0.05)
    hits, told = np.zeros(len(steps)), np.zeros(len(steps))
    for eye in eyes:
        for frame in range(len(places)):
            hit, known = eye.look(frame, places[frame] + ways[frame] * steps[:, None])
            hits += hit * known
            told += known
    on: Bool[ndarray, " n"] = hits / told.clip(1.0) > 0.5
    middle: int = int(np.abs(steps - 0.3).argmin())
    tip, back = middle, int(np.abs(steps).argmin())
    while tip + 1 < len(steps) and on[tip + 1]:
        tip += 1
    while back > 0 and on[back - 1]:
        back -= 1
    return float(round(steps[back], 3)), float(round(steps[tip], 3))


def _refined(
    eyes: list[_Eye], palm: Float64[ndarray, "frames 3"], ways: Float64[ndarray, "frames 3"], tip: float
) -> tuple[Float64[ndarray, "frames 3"], Float64[ndarray, "frames 3"]]:
    """Places within 10 cm of the palm, and ways, that score better: 8 rounds of 400 random changes per frame, each round smaller."""
    rng: np.random.Generator = np.random.default_rng(0)
    along: Float64[ndarray, " n"] = np.linspace(0.1, tip - 0.03, 28)
    places, ways = palm.copy(), ways.copy()
    for size in 0.7 ** np.arange(8):
        for frame in range(len(palm)):
            shift: Float64[ndarray, "m 3"] = places[frame] - palm[frame] + rng.normal(size=(400, 3)) * 0.04 * size
            shift *= np.minimum(1.0, 0.10 / np.linalg.norm(shift, axis=1, keepdims=True).clip(1e-9))
            way: Float64[ndarray, "m 3"] = ways[frame] + rng.normal(size=(400, 3)) * 0.10 * size
            shift[0], way[0] = places[frame] - palm[frame], ways[frame]
            way /= np.linalg.norm(way, axis=1, keepdims=True)
            middle: Float64[ndarray, "3"] = _between_neighbours(ways, frame)
            lean: Float64[ndarray, " m"] = np.degrees(np.arccos(np.clip(way @ (middle / np.linalg.norm(middle)), -1.0, 1.0)))
            drift: Float64[ndarray, " m"] = np.linalg.norm(shift - _between_neighbours(places - palm, frame), axis=1)
            worth: Float64[ndarray, " m"] = _score(eyes, frame, palm[frame] + shift, way, along, tip) - 0.3 * np.linalg.norm(shift, axis=1)
            worth -= 0.02 * np.minimum(lean / 5.0, 4.0) ** 2 + 0.02 * np.minimum(drift / 0.03, 4.0) ** 2
            best: int = int(worth.argmax())
            places[frame], ways[frame] = palm[frame] + shift[best], way[best]
    return places, ways


def _between_neighbours(values: Float64[ndarray, "frames 3"], frame: int) -> Float64[ndarray, "3"]:
    """What the frames beside one say of it: their middle; at an end of the clip, the motion of the next two carried on."""
    last: int = len(values) - 1
    if last < 2:
        return values[frame]
    if frame in (0, last):
        step: int = 1 if frame == 0 else -1
        return 2.0 * values[frame + step] - values[frame + 2 * step]
    return 0.5 * (values[frame - 1] + values[frame + 1])


def _smoothed(values: Float64[ndarray, "frames 3"]) -> Float64[ndarray, "frames 3"]:
    """Without the trembling of single frames; the ends stay, for a one-sided mean would lag behind the motion."""
    smooth: Float64[ndarray, "frames 3"] = gaussian_filter1d(values, 0.7, axis=0)
    smooth[[0, -1]] = values[[0, -1]]
    return smooth


def rod_masks(clip: MultiViewClip, finds: Sequence[Bool[Tensor, "frames h w"]], rods: Sequence[Rod]) -> tuple[UInt8[Tensor, "frames h w"], ...]:
    """Per camera an id image: the holder's number + 1 on the finds that lie on their rod, 0 elsewhere."""
    masks: list[UInt8[Tensor, "frames h w"]] = []
    for K, pose, found in zip(clip.K.double().numpy(), clip.world_T_cam.double().numpy(), finds, strict=True):
        ids: UInt8[ndarray, "frames h w"] = np.zeros(found.shape, dtype=np.uint8)
        for rod in rods:
            ends: Float64[ndarray, "frames 2 3"] = rod.places[:, None] + rod.ways[:, None] * np.array([rod.back, rod.tip])[:, None]
            cam: Float64[ndarray, "frames 2 3"] = (ends - pose[:3, 3]) @ pose[:3, :3]
            for frame in np.flatnonzero((cam[..., 2] > 0.1).all(axis=1)):
                a, b = ((cam[frame] @ K.T)[:, :2] / cam[frame, :, 2:]).round().astype(int).tolist()
                near: Bool[ndarray, "h w"] = cv2.line(np.zeros(found.shape[1:], np.uint8), a, b, 1, 2 * NEAR_PX + 1) > 0
                ids[frame][found[frame].numpy() & near] = rod.person + 1
        masks.append(torch.from_numpy(ids))
    return tuple(masks)


def rod_body(rod: Rod, parents: Int64[Tensor, " bones"]) -> Body:
    """The rod as a body for the trainer: a thin skin along x that hangs on the first bone. The other bones only make the skeleton
    equal to the people's, which the trainer wants. From frame to frame it turns as little as it can, so it does not spin."""
    turns: list[Rotation] = [Rotation.align_vectors(rod.ways[:1], [[1.0, 0.0, 0.0]])[0]]
    for a, b in zip(rod.ways, rod.ways[1:], strict=False):
        axis: Float64[ndarray, "3"] = np.cross(a, b)
        size: float = float(np.linalg.norm(axis))
        turns.append(Rotation.from_rotvec(axis / max(size, 1e-12) * np.arctan2(size, a @ b)) * turns[-1])
    rings, sides = 40, 8
    around: Float64[ndarray, " sides"] = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    along: Float64[ndarray, " rings"] = np.linspace(rod.back, rod.tip, rings)
    skin: Float64[ndarray, "v 3"] = np.stack(
        [np.repeat(along, sides), RADIUS_M * np.tile(np.cos(around), rings), RADIUS_M * np.tile(np.sin(around), rings)], axis=-1
    )
    edges: list[tuple[int, int]] = [(sides * ring + side, sides * ring + (side + 1) % sides) for ring in range(rings - 1) for side in range(sides)]
    frames: int = len(rod.places)
    poses: Float32[Tensor, "frames bones 3"] = torch.zeros(frames, len(parents), 3)
    poses[:, 0] = torch.from_numpy(np.stack([turn.as_rotvec() for turn in turns])).float()
    weights: Float32[Tensor, "v bones"] = torch.zeros(len(skin), len(parents))
    weights[:, 0] = 1.0
    return Body(
        person=HELD_ID + rod.person,
        rest_vertices=torch.from_numpy(skin).float(),
        faces=torch.tensor([triangle for a, b in edges for triangle in ((a, b, a + sides), (b, b + sides, a + sides))]),
        weights=weights,
        rest_joints=torch.zeros(len(parents), 3),
        parents=parents,
        poses=poses,
        places=torch.from_numpy(rod.places).float(),
        present=torch.ones(frames, dtype=torch.bool),
    )


def rod_entity(person: int) -> str:
    return f"{PRED_ROOT}/held/person_{person}"


def mask_entity(camera: str) -> str:
    return f"{PRED_ROOT}/held/masks/{camera}"


def write_held(
    folder: Path, segment: str, clip: MultiViewClip, rods: tuple[Rod, ...], masks: Sequence[UInt8[Tensor, "frames h w"]], run: RunStart
) -> None:
    """The layer: per holder the rod as a line in every frame, with its ends, and per camera the id images."""
    frames = rr.TimeColumn(FRAME_TIMELINE, sequence=clip.frame_indices.numpy())
    with atomic_recording(
        layer_file(folder, HELD_LAYER, segment), application_id="studiorecon", recording_id=segment, send_properties=False
    ) as recording:
        for rod in rods:
            lines: Float64[ndarray, "frames 2 3"] = rod.places[:, None] + rod.ways[:, None] * np.array([rod.back, rod.tip])[:, None]
            recording.log(rod_entity(rod.person), rr.AnyValues(back=[rod.back], tip=[rod.tip]), static=True)
            recording.send_columns(rod_entity(rod.person), indexes=[frames], columns=rr.LineStrips3D.columns(strips=list(lines.astype(np.float32))))
            sizes: list[int] = [3] * len(rod.places)
            places = rr.AnyValues.columns(places=rod.places.ravel()).partition(sizes)
            ways = rr.AnyValues.columns(ways=rod.ways.ravel()).partition(sizes)
            recording.send_columns(rod_entity(rod.person), indexes=[frames], columns=[*places, *ways])
        for camera, ids in zip(clip.camera_names, masks, strict=True):
            log_encoded_segmentation_images(
                recording, mask_entity(camera), [encode_segmentation_png(image) for image in ids.numpy()], indexes=[frames]
            )
        write_run_record(recording, run.finish(HELD_LAYER, segment))


def read_held(local: LocalSegment, clip: MultiViewClip) -> tuple[tuple[Rod, ...], tuple[UInt8[Tensor, "frames h w"], ...]]:
    """The ``held`` layer of a served clip, on the clip's frames: the rods, and per camera the id images.

    Raises:
        ValueError: If the layer lacks one of the frames.
    """
    table: pa.Table = (
        local.dataset.filter_segments(local.segment).filter_contents(f"{PRED_ROOT}/held/**").reader(index=FRAME_TIMELINE).to_arrow_table()
    )
    wanted: Int64[ndarray, " frames"] = clip.frame_indices.numpy()
    kept: Int64[ndarray, " rows"] = table.column(FRAME_TIMELINE).to_numpy().astype(np.int64)
    missing: list[int] = np.setdiff1d(wanted, kept).tolist()
    if missing:
        raise ValueError(f"{local.segment}: nothing is known of held things at the frames {missing}")
    table = table.take(np.searchsorted(kept, wanted))

    def rod(entity: str) -> Rod:
        places, ways = (np.array(table.column(f"{entity}:{name}").to_pylist(), dtype=np.float64) for name in ("places", "ways"))
        back, tip = (float(table.column(f"{entity}:{name}")[0].as_py()[0]) for name in ("back", "tip"))
        return Rod(person=int(entity.rpartition("_")[2]), places=places, ways=ways, back=back, tip=tip)

    rods: tuple[Rod, ...] = tuple(rod(name.removesuffix(":ways")) for name in sorted(table.column_names) if name.endswith(":ways"))

    def images(camera: str) -> UInt8[Tensor, "frames h w"]:
        cells = table.column(f"{mask_entity(camera)}:EncodedSegmentationImage:blob").to_pylist()
        return torch.from_numpy(np.stack([decode_segmentation_png(bytes(cell[0] if isinstance(cell, list) else cell)) for cell in cells]))

    return rods, tuple(images(camera) for camera in clip.camera_names)
