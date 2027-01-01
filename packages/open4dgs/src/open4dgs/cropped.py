"""One camera's frames or maps cropped to the person: what training reads of them, in a fraction of the memory.

With a masked, composited loss a pixel outside the person's matte counts as colour x 0, and the MoGe-2 prior's gate is
false there. So a camera needs only the small tiles that its matte touches, frame by frame (one box for the whole clip
soon covers the picture when the person stretches an arm). :class:`CroppedStack` gives the trainer the full-size frame,
with zeros in the other tiles, on the GPU when a step reads it. The stack itself can lie on the GPU or in host memory.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Int64, Shaped, UInt8
from torch import Tensor

TILE: int = 16
"""Side of a tile, pixels."""


@dataclass(frozen=True, slots=True)
class Tiles:
    """The tiles of a camera's frames that are kept."""

    ids: Int64[Tensor, " kept"]
    """Row-major index of each kept tile in its frame's tile grid, frame by frame; on the mattes' device."""
    starts: tuple[int, ...]
    """Frame f keeps ``ids[starts[f] : starts[f + 1]]``."""
    full_hw: tuple[int, int]
    """Size of a full frame, pixels."""

    @property
    def grid_hw(self) -> tuple[int, int]:
        """Rows and columns of tiles; the last ones may reach past the frame."""
        return -(-self.full_hw[0] // TILE), -(-self.full_hw[1] // TILE)


def matte_tiles(mattes: UInt8[Tensor, "frames h w"]) -> Tiles:
    """The tiles that each frame's matte touches.

    Enough for the prior too: its gate is true only well inside the matte (3 px of erosion), and the depth edges it looks
    at there are within 2 px, so on pixels of the matte.
    """
    touched: Bool[Tensor, "frames rows columns"] = F.max_pool2d((mattes > 0).float()[:, None], TILE, ceil_mode=True)[:, 0] > 0
    per_frame: list[int] = touched.sum(dim=(1, 2)).tolist()
    starts: list[int] = [0]
    for count in per_frame:
        starts.append(starts[-1] + count)
    return Tiles(torch.nonzero(touched.flatten(1))[:, 1], tuple(starts), (mattes.shape[1], mattes.shape[2]))


@dataclass(frozen=True, slots=True)
class CroppedStack:
    """``[frames, h, w, ...]`` frames or maps kept in ``tiles`` only; zero elsewhere."""

    data: Shaped[Tensor, "kept tile tile *channels"]
    tiles: Tiles
    unit: bool = False
    """The 8-bit values stand for 0..1 (a matte): :meth:`frame` returns them as float32."""

    @classmethod
    def crop(cls, full: Shaped[Tensor, "frames h w *channels"], tiles: Tiles, device: torch.device, unit: bool = False) -> "CroppedStack":
        """``full`` in ``tiles``, copied to ``device``."""
        ids: Tensor = tiles.ids.to(full.device)
        kept: list[Tensor] = [_split(frame, tiles)[ids[start:end]] for frame, start, end in zip(full, tiles.starts[:-1], tiles.starts[1:], strict=True)]
        return cls(torch.cat(kept).to(device), tiles, unit)

    @classmethod
    def crop_frames(
        cls,
        full: Shaped[Tensor, "sub h w *channels"],
        frame_indices: Sequence[int],
        tiles: Tiles,
        device: torch.device,
        unit: bool = False,
    ) -> "CroppedStack":
        """Crop ``full`` (only the frames at ``frame_indices``) into a full-length stack where other frames hold zero tiles."""
        num_frames: int = len(tiles.starts) - 1
        by_frame: dict[int, int] = {int(f): i for i, f in enumerate(frame_indices)}
        ids: Tensor = tiles.ids.to(full.device)
        kept: list[Tensor] = []
        kept_ids: list[Tensor] = []
        starts: list[int] = [0]
        for f in range(num_frames):
            slot: int | None = by_frame.get(f)
            if slot is not None:
                start, end = tiles.starts[f], tiles.starts[f + 1]
                frame_ids: Tensor = ids[start:end]
                kept.append(_split(full[slot], tiles)[frame_ids])
                kept_ids.append(frame_ids)
                starts.append(starts[-1] + (end - start))
            else:
                starts.append(starts[-1])
        tail_shape: tuple[int, ...] = tuple(full.shape[3:])
        data: Tensor = torch.cat(kept).to(device) if kept else torch.empty((0, TILE, TILE, *tail_shape), dtype=full.dtype, device=device)
        out_ids: Tensor = torch.cat(kept_ids).to(tiles.ids.device) if kept_ids else torch.empty((0,), dtype=tiles.ids.dtype, device=tiles.ids.device)
        return cls(data, Tiles(out_ids, tuple(starts), tiles.full_hw), unit)

    @property
    def shape(self) -> tuple[int, ...]:
        """The full-size shape."""
        return (len(self.tiles.starts) - 1, *self.tiles.full_hw, *self.data.shape[3:])

    def frame(self, index: int, device: torch.device) -> Shaped[Tensor, "h w *channels"]:
        """Frame ``index`` at full size on ``device``."""
        start, end = self.tiles.starts[index : index + 2]
        rows, columns = self.tiles.grid_hw
        height, width = self.tiles.full_hw
        kept: Tensor = self.data[start:end].to(device)
        grid: Tensor = torch.zeros((rows * columns, *kept.shape[1:]), dtype=kept.dtype, device=device)
        grid[self.tiles.ids[start:end].to(device)] = kept
        full: Tensor = grid.unflatten(0, (rows, columns)).transpose(1, 2).reshape(rows * TILE, columns * TILE, *kept.shape[3:])[:height, :width]
        return (full.float() / 255.0).clamp(0.0, 1.0) if self.unit else full


def _split(frame: Shaped[Tensor, "h w *channels"], tiles: Tiles) -> Shaped[Tensor, "grid tile tile *channels"]:
    """All tiles of ``frame``, row-major; pixels past its edge are zero."""
    rows, columns = tiles.grid_hw
    padded: Tensor = frame
    if tiles.full_hw != (rows * TILE, columns * TILE):
        padded = torch.zeros((rows * TILE, columns * TILE, *frame.shape[2:]), dtype=frame.dtype, device=frame.device)
        padded[: frame.shape[0], : frame.shape[1]] = frame
    return padded.reshape(rows, TILE, columns, TILE, *frame.shape[2:]).transpose(1, 2).flatten(0, 1)


@dataclass(frozen=True, slots=True)
class CroppedPriors:
    """MoGe-2 maps cropped to the person, one of each per camera (``open4dgs.prior.ClipPriors`` cropped)."""

    depth: tuple[CroppedStack, ...]
    """float16 metric depth, 0 where invalid."""
    normals: tuple[CroppedStack, ...]
    """Coded normals (``encode_normals``)."""


class CroppedFrame(NamedTuple):
    """One frame of a :class:`CroppedStack`, not yet expanded."""

    stack: CroppedStack
    index: int

    def to(self, device: torch.device) -> Tensor:
        """The frame at full size on ``device``."""
        return self.stack.frame(self.index, device)


def frame_on(stack: Shaped[Tensor, "frames h w *channels"] | CroppedStack, index: int, device: torch.device) -> Shaped[Tensor, "h w *channels"]:
    """Frame ``index`` of a full-size or cropped stack, at full size on ``device``."""
    return stack.frame(index, device) if isinstance(stack, CroppedStack) else stack[index].to(device)
