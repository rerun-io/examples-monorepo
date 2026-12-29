from dataclasses import dataclass
from pathlib import Path

import numpy as np

from simtwin import person
from simtwin.adapter_form_hoi import load_form_hoi_episode


@dataclass
class Config:
    episode_id: str = "2026-02-20_17-04-41_blue_trash_can_drag_003"
    assets: Path = Path.home() / ".cache/huggingface/hub/models--nvidia--SOMA-X/snapshots"
    output: Path = Path("run_out/person")


def main(config: Config) -> None:
    import cv2

    cv2.setNumThreads(2)
    ep = load_form_hoi_episode(config.episode_id)
    assets = config.assets if (config.assets / "SOMA_neutral.npz").exists() else next(config.assets.glob("*/SOMA_neutral.npz")).parent
    v, j, f, info = person.body(ep, assets)
    print(v.shape, v[:-1, :, 2].min(), f.shape, flush=True)
    fit = set(np.linspace(0, ep.frame_count - 1, 32, dtype=int).tolist())
    evaluate = set(np.linspace(10, ep.frame_count - 11, 25, dtype=int).tolist()) - fit
    data = person.samples(ep, fit, evaluate)
    person.reconstruct(config.output.resolve(), ep, v, j, f, info, fit, evaluate, data)
