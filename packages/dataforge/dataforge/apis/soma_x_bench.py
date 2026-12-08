"""``dataforge-soma-x-bench``: time somafit (GPU, CPU) against py-soma-x's PoseInversion on every hand of a set of GSI
pose layers, and check somafit's accuracy band.

Each backend fits every hand once per run; runs interleave the backends, so drift hits them alike. somafit takes the hands'
MANO parameters and poses MANO itself, inside its timed fit; upstream takes the vertices py-soma-x's MANO poses (untimed).
The first run's fits go through the band check (``band.check``) against upstream's (``upstream.UpstreamFitter``), hand by
hand; the command exits non-zero when a hand is out of band.

The band and upstream are somafit's test oracle (``packages/somafit/tests``), outside its runtime package: the
dataforge-soma-x environments install somafit editable, so the bench imports them from beside it.
"""

import dataclasses
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import somafit
from jaxtyping import Float32, Float64
from numpy import ndarray
from somafit import Device, Fitted, Side

from dataforge import soma_x
from dataforge.datasets.gsi_robocap_hands import read_hands
from dataforge.soma_x_fit import HandFitter, mano_model, soma_assets

sys.path.append(str(Path(somafit.__file__).resolve().parents[1] / "tests"))
from band import BandReport, check, compare  # noqa: E402, F401  (compare: re-exported for dataforge's bench tests)
from upstream import UpstreamFitter, reference_pose  # noqa: E402

type HandKey = tuple[Side, bool]
"""A fitter's side and shape fix."""


@dataclass
class Config:
    """Benchmark somafit against upstream on GSI hands."""

    pose_dir: Path
    """dataforge's ``pose/`` directory of GSI segments (``<output_root>/pose``)."""
    runs: int = 3
    """Timed passes over every hand, per backend."""
    devices: tuple[Device, ...] = ("gpu", "cpu")
    """somafit devices to time."""
    upstream: bool = True
    """Time upstream too and check the band of every device against it (py-soma-x on CUDA)."""
    copy: bool = False
    """Copy every GPU result out of pinned memory (``np.array``) inside the timed pass, to price it (the GPU only: the
    other backends return pageable arrays)."""


def copied(fitted: Fitted) -> Fitted:
    """``fitted`` with every array copied to pageable memory; an absent optional field (``mano_joints=None``) stays absent."""
    return dataclasses.replace(
        fitted, **{field.name: np.array(value) for field in dataclasses.fields(Fitted) if (value := getattr(fitted, field.name)) is not None}
    )


def fit_pass(hands: list[soma_x.SourceHand], fit: Callable[[int, soma_x.SourceHand], Fitted], *, copy: bool) -> tuple[float, list[Fitted]]:
    """Fit every hand once (``fit(index, hand)``); the wall time of the pass and the fits (``copy``: copied inside it)."""
    fits: list[Fitted] = []
    start: float = time.perf_counter()
    for index, hand in enumerate(hands):
        fitted: Fitted = fit(index, hand)
        fits.append(copied(fitted) if copy else fitted)
    return time.perf_counter() - start, fits


def band_of(hands: list[soma_x.SourceHand], fitters: dict[HandKey, HandFitter], new: list[Fitted], ref: list[Fitted]) -> list[BandReport]:
    """The band of every hand's fit against upstream's."""
    return [check(fitters[(hand.side, hand.fix_left_shapedirs)], a, b, hand.keypoints) for hand, a, b in zip(hands, new, ref, strict=True)]


def report_bands(bands: dict[str, list[BandReport]], labels: list[str]) -> None:
    """Print each device's band summary and every hand out of band (``labels``: one per hand), then raise ``SystemExit``
    with a failing status when any hand of any device is out of band."""
    failed: list[str] = []
    for device, reports in bands.items():
        out: list[int] = [index for index, report in enumerate(reports) if not report.ok]
        print(
            f"band {device}: {len(reports) - len(out)}/{len(reports)} hands in band; worst vertex p99 {max(r.vertex_p99_mm for r in reports):.4f} mm, "
            f"joint p99 {max(r.joint_p99_mm for r in reports):.4f} mm, root p99 {max(r.root_p99_mm for r in reports):.4f} mm, "
            f"rotation p99 {max(r.rotation_p99_deg for r in reports):.4f} deg, joint rotation p99 {max(r.joint_rotation_p99_deg for r in reports):.4f} deg, "
            f"fit_error excess {max(float(r.fit_error_excess_mm.max()) for r in reports):+.4f} mm, "
            f"joint_error excess {max(float(r.joint_error_excess_mm.max()) for r in reports):+.4f} mm, "
            f"trust flips {sum(int(r.trust_flips.sum()) for r in reports)}"
        )
        for index in out:
            print(f"  out of band: hand {index} ({labels[index]}): {reports[index].summary()}")
        if out:
            failed.append(f"{device} {len(out)}/{len(reports)}")
    if failed:
        raise SystemExit(f"out of band: {', '.join(failed)} hands")


def main(config: Config) -> None:
    """Load the hands, warm every backend up on its largest hand, time ``runs`` interleaved passes, report times and band."""
    start: float = time.perf_counter()
    hands: list[soma_x.SourceHand] = [hand for path in sorted(config.pose_dir.glob("*.rrd")) for hand in read_hands(path) if len(hand.wrist)]
    frames: Float64[ndarray, "h"] = np.array([len(hand.wrist) for hand in hands], dtype=np.float64)
    print(f"{len(hands)} hands, {int(frames.sum()):,} hand-frames, read in {time.perf_counter() - start:.1f} s")
    keys: list[HandKey] = sorted({(hand.side, hand.fix_left_shapedirs) for hand in hands})
    fast: dict[Device, dict[HandKey, HandFitter]] = {
        device: {(side, fix): HandFitter(side, mano_model=mano_model(side), fix_left_shapedirs=fix, device=device) for side, fix in keys}
        for device in config.devices
    }
    backends: dict[str, Callable[[int, soma_x.SourceHand], Fitted]] = {
        device: lambda index, hand, fitters=fitters: fitters[(hand.side, hand.fix_left_shapedirs)].fit(hand.betas, hand.rotations, hand.wrist)
        for device, fitters in fast.items()
    }
    if config.upstream:
        assets: Path = soma_assets()
        upstream: dict[HandKey, UpstreamFitter] = {
            (side, fix): UpstreamFitter(side, mano_model=mano_model(side), soma_assets=assets, fix_left_shapedirs=fix) for side, fix in keys
        }
        vertices: list[Float32[ndarray, "n 778 3"]] = [reference_pose(hand.side, hand.fix_left_shapedirs, hand.betas, hand.rotations, hand.wrist)[0] for hand in hands]
        backends["upstream"] = lambda index, hand: upstream[(hand.side, hand.fix_left_shapedirs)].fit(hand.betas, vertices[index], hand.wrist)
    for fit in backends.values():
        for key in keys:
            largest: int = max((index for index, hand in enumerate(hands) if (hand.side, hand.fix_left_shapedirs) == key), key=lambda index: len(hands[index].wrist))
            fit(largest, hands[largest])

    times: dict[str, list[float]] = {name: [] for name in backends}
    first: dict[str, list[Fitted]] = {}
    for run in range(config.runs):
        for name, fit in backends.items():
            seconds, fits = fit_pass(hands, fit, copy=config.copy and name == "gpu")
            times[name].append(seconds)
            if run == 0:
                first[name] = fits
        print(f"run {run + 1}/{config.runs}: " + ", ".join(f"{name} {times[name][-1]:.3f} s" for name in backends))
    for name, seconds in times.items():
        ratio: str = f", {statistics.median(times['upstream']) / statistics.median(seconds):.1f}x upstream" if "upstream" in times else ""
        print(f"{name}: median {statistics.median(seconds):.3f} s, A/A spread {max(seconds) - min(seconds):.3f} s{ratio}")

    if config.upstream:
        bands: dict[str, list[BandReport]] = {device: band_of(hands, fast[device], first[device], first["upstream"]) for device in config.devices}
        report_bands(bands, [f"{hand.side}, {len(hand.wrist)} frames" for hand in hands])
