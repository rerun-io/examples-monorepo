"""Where the ETH research collection serves EuRoC: one zip per room, for every reader of the archives (euroc, vslam-lab)."""

from __future__ import annotations

from dataforge import transports

BITSTREAMS: str = "https://www.research-collection.ethz.ch/server/api/core/bitstreams"
"""The ETH research collection's file endpoint: ``<BITSTREAMS>/<uuid>/content``."""

ROOMS: dict[str, tuple[str, transports.FileIntegrity]] = {
    "machine_hall": ("7b2419c1-62b5-4714-b7f8-485e5fe3e5fe", transports.FileIntegrity(12_683_729_426, "md5", "363f5c2502b469cdd97ef85997714806")),
    "vicon_room1": ("02ecda9a-298f-498b-970c-b7c44334d880", transports.FileIntegrity(6_042_263_426, "md5", "5ce06b405827e453a82523d3ca9c2fd0")),
    "vicon_room2": ("ea12bc01-3677-4b4c-853d-87c7870b8c44", transports.FileIntegrity(6_013_384_949, "md5", "c6347f4e0476aaa9a43a919c163c49c5")),
}
"""EuRoC's smallest download units: one zip per room, holding a ROS bag and an ASL zip (``<room>/<seq>/<seq>.zip``) per
sequence; bitstream uuid, size and the MD5 the collection's API lists (``<BITSTREAMS>/<uuid>``, 2026-11-30)."""

EUROC_SEQUENCES: dict[str, str] = {
    **{name: "machine_hall" for name in ("MH_01_easy", "MH_02_easy", "MH_03_medium", "MH_04_difficult", "MH_05_difficult")},
    **{name: "vicon_room1" for name in ("V1_01_easy", "V1_02_medium", "V1_03_difficult")},
    **{name: "vicon_room2" for name in ("V2_01_easy", "V2_02_medium", "V2_03_difficult")},
}
"""Every sequence and the room archive that holds it."""

EUROC_SMOKE_SEGMENTS: tuple[str, ...] = (
    "V1_01_easy",  # slow motion, the cleanest case
    "V1_02_medium",  # the smallest ASL zip (668 MB)
    "V1_03_difficult",  # fast motion and motion blur, the hardest of the room
)
"""Smoke sequences of every EuRoC reader: all three of ``vicon_room1``, one 6.04 GB archive."""

EUROC_FINAL_PER_RAW: float = 0.0147
"""Measured 2026-12-07 on all 11 sequences (NAS ``dataforge-rrd/euroc``, timing/convert.jsonl of 2026-11-30): 0.364 GB of
layers from the 24.7 GB of the three room archives."""


def room_url(room: str) -> str:
    """URL of one room's archive (a key of ``ROOMS``)."""
    return f"{BITSTREAMS}/{ROOMS[room][0]}/content"
