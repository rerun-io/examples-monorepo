"""Build CPU-only evidence for the annotated FORM-HOI lab."""

from dataclasses import dataclass
from pathlib import Path

import cv2

from simtwin.adapter_form_hoi import load_form_hoi_episode
from simtwin.paths import DEFAULT_FORM_HOI_RAW_ROOT, MAIN_EPISODE
from simtwin.room_evidence import export, fuse, sharing
from simtwin.types import RoomInventory, RoomPlanes, load_json_record, save_json_record


@dataclass(frozen=True, slots=True)
class Config:
    out: Path = Path("run_out/room_evidence")
    raw_root: Path = DEFAULT_FORM_HOI_RAW_ROOT
    frames: int = 64
    existing: Path | None = None


def main(config: Config) -> None:
    cv2.setNumThreads(2)
    e = load_form_hoi_episode(MAIN_EPISODE, config.raw_root)
    for sub in ("plates", "crops"):
        (config.out / sub).mkdir(parents=True, exist_ok=True)
    if config.existing:
        import numpy as np

        from simtwin.room_evidence import fuse_depth, iter_depth_frames_m, masks, remove_bystanders

        data = {}
        ids = np.linspace(0, e.frame_count - 1, 5, dtype=int).tolist()
        for c in e.cameras:
            v = c.name
            excluded = masks(e, v, ids)
            frames = []
            for i, d in iter_depth_frames_m(e.depth_mkv_path(v), set(ids)):
                d[cv2.resize(excluded[i], d.shape[::-1], interpolation=cv2.INTER_AREA) > 0] = np.nan
                frames.append(d)
            path = config.existing / "plates" / f"{v}.png"
            plate = cv2.imread(str(path))
            if plate is None:
                raise ValueError(path)
            data[v] = (plate[:, :, ::-1].copy(), *fuse_depth(np.stack(frames)))
        remove_bystanders(data)
    else:
        data = {c.name: fuse(e, c.name, config.frames) for c in e.cameras}
        export(e, data, config.out)
    inv = load_json_record(RoomInventory, (config.existing or config.out) / "inventory.json")
    planes = load_json_record(RoomPlanes, (config.existing or config.out) / "room_planes.json")
    save_json_record(sharing(e, data, config.out, inv, planes), config.out / "room_sharing.json")
