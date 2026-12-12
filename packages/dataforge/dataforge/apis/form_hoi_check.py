"""``dataforge-form-hoi-check``: how well FORM-HOI's SOMA and MHR releases agree with each other, the masks and the depth.

A check of the release, not part of the conversion, so no pipeline run measures it: for each selected extracted episode
it poses SOMA (``dataforge.datasets.form_hoi_forward``), takes the shipped MHR mesh, measures every ``stride``-th frame
(``dataforge.datasets.form_hoi_alignment``) and prints the table. It writes nothing. Runs in the ``dataforge-soma-x`` environment.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dataforge.datasets import form_hoi_alignment as align
from dataforge.datasets.form_hoi import FormHoiConfig, FormHoiDataset
from dataforge.datasets.form_hoi_body import SOMA_LOD, BodyTrack, SomaLod, mhr_track, read_mhr_mesh, read_mhr_params, read_soma_params
from dataforge.datasets.form_hoi_forward import soma_track, soma_x_assets
from dataforge.datasets.form_hoi_source import FormHoiEpisode, read_episode
from dataforge.identity import SequenceIdentity


@dataclass
class Config:
    """Measure the agreement of FORM-HOI's body releases on extracted episodes."""

    sequences: tuple[str, ...] | None = None
    """Episodes to check, named as every verb names them; None checks every extracted episode under the raw root."""
    stride: int = 10
    """Measure every n-th frame (10: 3 Hz, about 60 s on a 1,071-frame episode)."""
    soma_lod: SomaLod = SOMA_LOD
    """SOMA's level of detail (the layer's)."""
    device: Literal["cuda", "cpu"] = "cuda"
    """Where the SOMA forward runs."""
    assets: Path | None = None
    """Local SOMA-X directory; None takes the pinned snapshot."""


def check_episode(config: Config, episode: FormHoiEpisode, assets: Path) -> align.Alignment:
    """SOMA (posed) and the shipped MHR mesh of one episode, measured on every ``config.stride``-th frame."""
    soma: BodyTrack = soma_track(read_soma_params(episode.soma_params_path), assets=assets, lod=config.soma_lod, device=config.device)
    mhr: BodyTrack = mhr_track(read_mhr_params(episode.mhr_params_path), read_mhr_mesh(episode.mhr_mesh_path))
    return align.measure(episode, {"soma": soma, "mhr": mhr}, config.stride)


def main(config: Config) -> None:
    """Print the alignment table of every selected episode."""
    if config.stride < 1:
        raise ValueError(f"stride must be positive, got {config.stride}")
    episodes: list[tuple[SequenceIdentity, Path]] = FormHoiDataset(FormHoiConfig(sequences=config.sequences)).selected()
    assets: Path = soma_x_assets(config.assets)
    print(f"dataforge-form-hoi-check: {len(episodes)} episode(s), every {config.stride}th frame")
    for identity, source in episodes:
        started: float = time.perf_counter()
        align.print_table(identity, check_episode(config, read_episode(source), assets))
        print(f"    measured in {time.perf_counter() - started:.1f} s")
