"""Calibrate PromptDA's FP8 engine on raw ARKitScenes Training captures.

Pairs every wide frame of a capture's middle 90 % with its low-resolution depth (the raw conversion's nearest-time
rule and tolerance), picks ``frames_per_capture`` pairs spread evenly over the paired frames, runs the torch network over
them with activation hooks, and writes the calibration recording (``prompt_da_quantize.save_calibration``, with the
checkpoint identity and network size) that ``PromptDATrtPredictor(precision="fp8", calibration_path=...)`` and
``prompt-da-arkitscenes-register-raw --precision fp8`` read. Use Training captures only: calibrating on frames you
evaluate on tunes on them.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from dataforge.datasets.arkitscenes_clock import path_timestamps, recover_clock_from_packets
from dataforge.datasets.arkitscenes_mov import demux_metadata_streams, track_packet_times
from dataforge.datasets.arkitscenes_source import sorted_timestamped_paths
from jaxtyping import Float32, Float64, UInt8
from monopriors.models.depth_completion.base_completion_depth import preprocess_completion_batch
from monopriors.models.depth_completion.prompt_da import ModelType, load_promptda_network, network_image_hw
from monopriors.models.depth_completion.prompt_da_export import ResolvedCheckpoint, resolve_checkpoint
from monopriors.models.depth_completion.prompt_da_quantize import PromptDACalibration, calibrate_promptda, save_calibration
from numpy import ndarray
from torch import Tensor
from torchcodec.decoders import VideoDecoder

from rerun_prompt_da.apis.prompt_da_arkitscenes_raw import PAIRING_TOLERANCE_S, WIDE_HEIGHT, WIDE_WIDTH, nearest_timestamped_path


@dataclass
class PromptDACalibrateConfig:
    """Which network and which Training captures to calibrate on."""

    output: Path
    """Calibration recording (``.rrd``) to write."""
    video_ids: list[str] = field(default_factory=lambda: ["41418155", "47895946", "48017950", "47670311", "47333219", "44796691"])
    """Training captures under ``raw_dir/Training`` (default: the six the promptda-10x quant lane calibrated on)."""
    raw_dir: Path = Path("../arkitscenes-download/data/raw")
    """Root containing the Training raw sequence directories."""
    frames_per_capture: int = 4
    """Paired frames sampled per capture."""
    model_type: ModelType = "small"
    """PromptDA architecture of the network to calibrate."""
    checkpoint_path: Path | None = None
    """Local upstream-format checkpoint (e.g. the distilled student) instead of the Hugging Face weights."""
    max_image_size: int = 504
    """Longest network side; must match the engine the calibration is for (1440x1920 -> 378x504 at 504)."""
    device: str = "cuda"
    """Device the network runs on while calibrating."""


def spread_pairs(wide_times: Float64[ndarray, "n"], depth_paths: list[Path], depth_times: Float64[ndarray, "d"], count: int) -> list[tuple[int, Path]]:
    """Pick ``count`` (wide frame, depth file) pairs spread evenly over the paired frames of a capture's middle 90 %.

    Args:
        wide_times: ARKit uptime of every wide frame.
        depth_paths: Timestamp-sorted low-resolution depth files.
        depth_times: ``path_timestamps(depth_paths)``.
        count: Pairs to pick.

    Returns:
        ``count`` pairs in frame order, each depth file at most once.

    Raises:
        ValueError: Fewer than ``count`` distinct pairs exist.
    """
    paired: list[tuple[int, Path]] = []
    for frame_index in range(int(len(wide_times) * 0.05), int(len(wide_times) * 0.95)):
        depth_path: Path | None = nearest_timestamped_path(depth_paths, float(wide_times[frame_index]), PAIRING_TOLERANCE_S, timestamps=depth_times)
        if depth_path is not None and (not paired or paired[-1][1] != depth_path):
            paired.append((frame_index, depth_path))
    if len(paired) < count:
        raise ValueError(f"only {len(paired)} wide frames pair with a distinct depth within {PAIRING_TOLERANCE_S} s; {count} requested")
    return [paired[int(position)] for position in np.linspace(0, len(paired) - 1, count).round()]


def calibration_frames(
    raw_dir: Path, video_ids: list[str], frames_per_capture: int, image_hw: tuple[int, int], device: str
) -> Iterator[tuple[Float32[Tensor, "1 3 h w"], Float32[Tensor, "1 1 192 256"]]]:
    """Yield network-ready (image, prompt) pairs from Training captures, ``frames_per_capture`` each.

    Raises:
        FileNotFoundError: When a capture is not under ``raw_dir/Training``.
        ValueError: Naming the capture when it has too few paired frames.
    """
    for video_id in video_ids:
        sequence_dir: Path = raw_dir / "Training" / video_id
        if not sequence_dir.is_dir():
            raise FileNotFoundError(f"{sequence_dir} missing (calibration uses Training captures only)")
        mov_path: Path = sequence_dir / f"{video_id}.mov"
        depth_paths: list[Path] = sorted_timestamped_paths(sequence_dir / "lowres_depth")
        packets = demux_metadata_streams(mov_path, (1, 3))
        alignment = recover_clock_from_packets(packets[1], packets[3], depth_paths)
        wide_times: Float64[ndarray, "n"] = np.asarray(track_packet_times(mov_path, 0) + alignment.offset_seconds, dtype=np.float64)
        try:
            pairs: list[tuple[int, Path]] = spread_pairs(wide_times, depth_paths, path_timestamps(depth_paths), frames_per_capture)
        except ValueError as error:
            raise ValueError(f"capture {video_id}: {error}") from error
        decoder: VideoDecoder = VideoDecoder(mov_path, device="cpu", seek_mode="exact", dimension_order="NHWC")
        for frame_index, depth_path in pairs:
            rgb_bhw3: UInt8[Tensor, "1 h w 3"] = decoder.get_frames_at([frame_index]).data
            depth_mm: ndarray | None = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
            if depth_mm is None:
                raise ValueError(f"failed to decode {depth_path}")
            prompt_bhw: Float32[Tensor, "1 192 256"] = torch.from_numpy(depth_mm.astype(np.float32) / 1000.0)[None]
            yield preprocess_completion_batch(rgb_bhw3.to(device), prompt_bhw.to(device), image_hw)
        print(f"[calibrate] {video_id}: {len(pairs)} frames")


def main(config: PromptDACalibrateConfig) -> None:
    """Calibrate and write the calibration recording."""
    image_hw: tuple[int, int] = network_image_hw((WIDE_HEIGHT, WIDE_WIDTH), config.max_image_size)
    checkpoint: ResolvedCheckpoint = resolve_checkpoint(config.model_type, config.checkpoint_path)
    network = load_promptda_network(config.model_type, checkpoint.path).to(config.device)
    calibration: PromptDACalibration = calibrate_promptda(
        network, calibration_frames(config.raw_dir, config.video_ids, config.frames_per_capture, image_hw, config.device), checkpoint.identity
    )
    save_calibration(calibration, config.output)
    print(f"[calibrate] {calibration.frames} frames at {image_hw} -> {config.output}")
