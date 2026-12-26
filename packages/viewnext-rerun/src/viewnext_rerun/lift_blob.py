"""The studio's lift wire format: read and write the blobs of `/studio/api/lift` and `/studio/api/lift_multi`.

One lift: uint32 header length | JSON header | uint32 pixel index (N) | float32 points (N, 3) | uint8 colors (N, 3).
Points are OpenCV camera coordinates of the photo at the header's `width` x `height`. Several lifts:
uint32 count | per photo: uint32 length | lift.

Depths of views with known cameras (`/studio/api/lift_posed`): uint32 count | per view: uint32 header length |
JSON header (`width`, `height`, `crop`) | float32 depth (height, width), 0 where there is none.
"""

import json
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np
from jaxtyping import Float32, UInt8, UInt32
from numpy import ndarray


@dataclass(frozen=True, slots=True)
class Lift:
    """One photo's points."""

    header: dict[str, Any]
    """The JSON header, passed on to the studio with every key it holds."""
    index: UInt32[ndarray, "n"]
    """Row-major pixel index of each point."""
    points: Float32[ndarray, "n 3"]
    """Points in the photo's OpenCV camera frame, before `scale`."""
    colors: UInt8[ndarray, "n 3"]
    """RGB colour of each point."""


def unpack_lift(blob: bytes) -> Lift:
    header_bytes: int = struct.unpack_from("<I", blob)[0]
    header: dict[str, Any] = json.loads(blob[4 : 4 + header_bytes])
    count: int = header["count"]
    start: int = 4 + header_bytes
    return Lift(
        header=header,
        index=np.frombuffer(blob, np.uint32, count, start),
        points=np.frombuffer(blob, np.float32, 3 * count, start + 4 * count).reshape(-1, 3),
        colors=np.frombuffer(blob, np.uint8, 3 * count, start + 16 * count).reshape(-1, 3),
    )


def pack_lift(lift: Lift) -> bytes:
    header: bytes = json.dumps(lift.header).encode()
    return struct.pack("<I", len(header)) + header + lift.index.tobytes() + lift.points.tobytes() + lift.colors.tobytes()


def unpack_lifts(blob: bytes) -> list[Lift]:
    lifts: list[Lift] = []
    offset: int = 4
    for _ in range(struct.unpack_from("<I", blob)[0]):
        size: int = struct.unpack_from("<I", blob, offset)[0]
        lifts.append(unpack_lift(blob[offset + 4 : offset + 4 + size]))
        offset += 4 + size
    return lifts


def pack_lifts(lifts: list[Lift]) -> bytes:
    blobs: list[bytes] = [pack_lift(lift) for lift in lifts]
    return struct.pack("<I", len(blobs)) + b"".join(struct.pack("<I", len(blob)) + blob for blob in blobs)


@dataclass(frozen=True, slots=True)
class PosedDepth:
    """The depth map of one view whose camera is known."""

    header: dict[str, Any]
    """`width`, `height`, the `crop` of the view the map covers (fractions x0, y0, x1, y1), and provenance."""
    depth: Float32[ndarray, "h w"]
    """Depth in the units of the given cameras; 0 where there is none."""


def pack_depths(depths: list[PosedDepth]) -> bytes:
    parts: list[bytes] = [struct.pack("<I", len(depths))]
    for item in depths:
        header: bytes = json.dumps(item.header).encode()
        parts += [struct.pack("<I", len(header)), header, item.depth.tobytes()]
    return b"".join(parts)


def unpack_depths(blob: bytes) -> list[PosedDepth]:
    depths: list[PosedDepth] = []
    offset: int = 4
    for _ in range(struct.unpack_from("<I", blob)[0]):
        header_bytes: int = struct.unpack_from("<I", blob, offset)[0]
        header: dict[str, Any] = json.loads(blob[offset + 4 : offset + 4 + header_bytes])
        offset += 4 + header_bytes
        shape: tuple[int, int] = (header["height"], header["width"])
        depth: Float32[ndarray, "h w"] = np.frombuffer(blob, np.float32, shape[0] * shape[1], offset).reshape(shape)
        depths.append(PosedDepth(header=header, depth=depth))
        offset += depth.nbytes
    return depths
