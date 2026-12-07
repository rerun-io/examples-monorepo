"""Behavioral tests for raw-disk ARKitScenes PromptDA inference.

Helpers shared with the catalog-dataloader tool are covered by
``test_prompt_da_arkitscenes.py``; timeline helpers live in
dataforge's ``test_arkitscenes_clock.py``.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

pytest.importorskip("pyarrow", reason="ARKitScenes catalog deps live in the prompt-da-stream envs")
pytest.importorskip("rerun.catalog", reason="ARKitScenes catalog deps live in the prompt-da-stream envs")
pytest.importorskip("imagecodecs", reason="ARKitScenes ingest deps live in the prompt-da-stream envs")
pytest.importorskip("torchcodec", reason="raw video decode deps live in the prompt-da-stream envs")
pytest.importorskip("arkitscenes_download", reason="ARKitScenes catalog deps live in the prompt-da-stream envs")
pytest.importorskip("dataforge", reason="the raw .mov decoders (dataforge) live in the prompt-da-stream envs")
pytest.importorskip("tsdf_rs", reason="the raw conversion's TSDF (packages/tsdf-rs) lives in the prompt-da-stream envs")

from rerun_prompt_da.apis.arkitscenes_shared import segments_to_process  # noqa: E402
from rerun_prompt_da.apis.prompt_da_arkitscenes_raw import (  # noqa: E402
    nearest_timestamped_path,
    raw_mov_path,
    raw_sequence_dir,
    rotate_depth_for_catalog,
)


def test_nearest_timestamped_path_enforces_pairing_tolerance() -> None:
    """Pair the closest sensor sample and reject one beyond two milliseconds."""
    paths = [Path("frame_1.000.png"), Path("frame_1.010.png"), Path("frame_1.020.png")]
    assert nearest_timestamped_path(paths, 1.0119, tolerance_s=0.002) == paths[1]
    assert nearest_timestamped_path(paths, 1.0121, tolerance_s=0.002) is None
    assert nearest_timestamped_path(paths, 1.016, tolerance_s=None) == paths[2]
    assert nearest_timestamped_path([], 1.0, tolerance_s=None) is None


def test_a_catalog_segment_id_finds_apples_folder_and_mov(tmp_path: Path) -> None:
    """``arkitscenes__42899799`` reads ``Validation/42899799/42899799.mov``; the recording keeps the catalog id."""
    folder: Path = tmp_path / "Validation" / "42899799"
    folder.mkdir(parents=True)
    (folder / "42899799.mov").touch()
    sequence_dir = raw_sequence_dir(tmp_path, "arkitscenes__42899799")
    assert sequence_dir == folder
    assert sequence_dir is not None
    assert raw_mov_path(sequence_dir).is_file()


def test_process_all_skips_existing_layer_and_missing_raw_data(tmp_path: Path) -> None:
    """Select only unfinished catalog segments that also exist on local disk."""
    (tmp_path / "Training" / "ready").mkdir(parents=True)
    rows = [
        {"rerun_segment_id": "done", "rerun_layer_names": ["base", "promptda_raw"]},
        {"rerun_segment_id": "ready", "rerun_layer_names": ["base"]},
        {"rerun_segment_id": "missing", "rerun_layer_names": ["base"]},
    ]

    def raw_data_available(segment_id: str) -> bool:
        return raw_sequence_dir(tmp_path, segment_id) is not None

    assert segments_to_process(rows, None, True, "promptda_raw", raw_data_available) == ["ready"]


def test_catalog_depth_rotation_reverses_unbaking() -> None:
    """Rotate landscape prediction back to the catalog's baked orientation."""
    baked = np.arange(6, dtype=np.uint16).reshape(3, 2)
    for quarter_turns in range(4):
        landscape = np.ascontiguousarray(np.rot90(baked, -quarter_turns))
        assert_array_equal(rotate_depth_for_catalog(landscape, quarter_turns), baked)


# --- serial vs pipelined conversion -------------------------------------------------------------------------------

import threading  # noqa: E402

import rerun as rr  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from dataforge.datasets.arkitscenes_rig import Intrinsics as TimedIntrinsics  # noqa: E402
from dataforge.datasets.arkitscenes_rig import Trajectory  # noqa: E402
from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402
from monopriors.models.depth_completion.prompt_da import PromptDAPredictor  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from trtkit import RuntimeSpec, TensorSpec  # noqa: E402

from rerun_prompt_da.apis.prompt_da_arkitscenes import PromptDADepthVideo  # noqa: E402
from rerun_prompt_da.apis.prompt_da_arkitscenes_raw import (  # noqa: E402
    DEPTH_PROMPTDA_RAW,
    BatchLoader,
    PairedBatch,
    PDAArkitScenesRawConfig,
    SegmentGeometry,
    convert_frames,
)
from rerun_prompt_da.tsdf_fusion import TsdfRsFuser  # noqa: E402

_NETWORK_HW: tuple[int, int] = (42, 56)


class _ImageAwareRuntime:
    """CPU stand-in for the engine: depth depends on both the image and the prompt, like the real network."""

    def __init__(self) -> None:
        self._spec = RuntimeSpec(
            inputs=(TensorSpec("image", (3, *_NETWORK_HW), torch.float32), TensorSpec("prompt_depth", (1, 192, 256), torch.float32)),
            outputs=(TensorSpec("depth", (1, *_NETWORK_HW), torch.float32),),
            max_batch_size=8,
        )

    @property
    def spec(self) -> RuntimeSpec:
        """Return the fixed runtime contract."""
        return self._spec

    def __call__(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Upsample the prompt and modulate it by image brightness (sub-millimetre detail survives quantisation)."""
        prompt_bchw: torch.Tensor = F.interpolate(inputs["prompt_depth"], size=_NETWORK_HW, mode="bilinear", align_corners=False)
        return {"depth": prompt_bchw * (0.9 + 0.2 * inputs["image"].mean(dim=1, keepdim=True))}


class _RecordingFuser(TsdfRsFuser):
    """The production fuser's interface, keeping every input in call order instead of integrating it.

    The TSDF is a deterministic function of its inputs and their order, so equal recorded inputs mean an equal mesh.
    """

    def __init__(self) -> None:
        super().__init__(voxel_size_m=0.05, max_depth_m=4.0)
        self.inputs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self.threads: set[str] = set()

    def fuse_frames(self, depth_hw: np.ndarray, K_33: np.ndarray, cam_T_world_44: np.ndarray, rgb_hw3: np.ndarray) -> None:
        """Record the frame and the thread that delivered it."""
        self.inputs.append((depth_hw.copy(), K_33.copy(), cam_T_world_44.copy(), rgb_hw3.copy()))
        self.threads.add(threading.current_thread().name)


def _synthetic_segment(seed: int, quarter_turns: int, frames: int, wide_drop: int) -> SegmentGeometry:
    """A segment whose poses wander around a 2 m-deep scene and whose focal length changes over time."""
    rng: np.random.Generator = np.random.default_rng(seed)
    times: np.ndarray = np.arange(frames, dtype=np.float64) / 60.0 + 100.0
    retained: int = frames - wide_drop
    k_matrices: np.ndarray = np.tile(np.array([[1400.0, 0.0, 960.0], [0.0, 1400.0, 720.0], [0.0, 0.0, 1.0]]), (2, 1, 1))
    k_matrices[1, 0, 0] = k_matrices[1, 1, 1] = 1450.0
    return SegmentGeometry(
        wide_source_times=times,
        wide_drop=wide_drop,
        video_times=times[wide_drop:] - times[wide_drop],
        poses=Trajectory(
            timestamps=times[wide_drop:],
            translation=rng.normal(scale=0.05, size=(retained, 3)),
            quaternion_xyzw=Rotation.from_rotvec(rng.normal(scale=0.05, size=(retained, 3))).as_quat(),
        ),
        wide_intrinsics=TimedIntrinsics(timestamps=np.array([times[0], times[frames // 2]]), matrices=k_matrices),
        quarter_turns=quarter_turns,
    )


def _synthetic_loader_factory(seed: int, unpaired: frozenset[int]) -> "Callable[[], BatchLoader]":
    """Deterministic decoded frames and prompts per chunk; frames in ``unpaired`` miss their depth pairing."""

    def make_loader() -> BatchLoader:
        def load(chunk: list[int]) -> PairedBatch:
            kept: list[int] = [index for index in chunk if index not in unpaired]
            rgbs: list[torch.Tensor] = []
            prompts: list[np.ndarray] = []
            confidences: list[np.ndarray] = []
            for index in kept:
                rng: np.random.Generator = np.random.default_rng((seed, index))
                coarse: torch.Tensor = torch.from_numpy(rng.integers(0, 256, size=(1, 3, 12, 16)).astype(np.float32))
                rgbs.append(F.interpolate(coarse, size=(1440, 1920), mode="bilinear")[0].permute(1, 2, 0).round().to(torch.uint8))
                prompts.append(rng.integers(500, 3500, size=(192, 256)).astype(np.uint16))
                confidences.append(rng.integers(0, 3, size=(192, 256)).astype(np.uint8))
            return PairedBatch(
                frame_indices=kept,
                rgb_bhw3=torch.stack(rgbs) if rgbs else None,
                prompt_depths_mm=prompts,
                confidences=confidences,
                skipped=len(chunk) - len(kept),
                decode_s=0.0,
            )

        return load

    return make_loader


class _RecordingDepthVideo(PromptDADepthVideo):
    """The production depth stream's interface, keeping every frame it is handed (in ``times_ns`` and, as millimetres,
    ``codes``) instead of encoding it, so no GPU is needed."""

    def add(self, timestamp_ns: int, predicted_depth_hw: np.ndarray) -> None:
        """Record the frame and its time."""
        self.times_ns.append(timestamp_ns)
        self.codes.append(predicted_depth_hw.copy())

    def flush(self) -> None:
        """Keep the recorded frames."""


def _convert(pipelined: bool, seed: int, quarter_turns: int, unpaired: frozenset[int]) -> tuple[_RecordingDepthVideo, _RecordingFuser, int]:
    """Run convert_frames over 3 chunks of 3 frames in one mode; return the depth stream, the fuser, and the inferred count."""
    frames: int = 12
    wide_drop: int = 2
    chunks: list[list[int]] = [list(range(wide_drop + start, min(frames, wide_drop + start + 3))) for start in range(0, 9, 3)]
    config = PDAArkitScenesRawConfig(pipelined=pipelined, batch_size=3, prefetch_batches=1)
    fuser = _RecordingFuser()
    depth_video = _RecordingDepthVideo(rr.RecordingStream("arkitscenes", send_properties=False), entity=DEPTH_PROMPTDA_RAW)
    stats = convert_frames(
        chunks,
        _synthetic_loader_factory(seed, unpaired),
        PromptDAPredictor(runtime=_ImageAwareRuntime()),
        _synthetic_segment(seed, quarter_turns, frames, wide_drop),
        fuser,
        depth_video,
        config,
        compute_device="cpu",
    )
    return depth_video, fuser, stats.inferred_frames


@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    seed=st.integers(0, 2**16),
    quarter_turns=st.integers(0, 3),
    unpaired=st.frozensets(st.integers(2, 10), max_size=4),
)
def test_pipelined_conversion_logs_and_fuses_exactly_what_the_serial_one_does(seed: int, quarter_turns: int, unpaired: frozenset[int]) -> None:
    """Same depth at the same times in the same order and the same fusion inputs in the same order."""
    serial_depth, serial_fuser, serial_count = _convert(False, seed, quarter_turns, unpaired)
    piped_depth, piped_fuser, piped_count = _convert(True, seed, quarter_turns, unpaired)

    expected_frames: int = 9 - len(unpaired & set(range(2, 11)))
    assert serial_count == piped_count == expected_frames == len(serial_depth.codes)
    assert piped_depth.times_ns == serial_depth.times_ns
    for piped_hw, serial_hw in zip(piped_depth.codes, serial_depth.codes, strict=True):
        assert_array_equal(piped_hw, serial_hw)
    assert len(piped_fuser.inputs) == len(serial_fuser.inputs) == expected_frames
    for piped_frame, serial_frame in zip(piped_fuser.inputs, serial_fuser.inputs, strict=True):
        for piped_array, serial_array in zip(piped_frame, serial_frame, strict=True):
            assert_array_equal(piped_array, serial_array)
    # One fusion worker at most: the TSDF volume is not thread-safe and integration order shapes the mesh.
    assert len(piped_fuser.threads) <= 1


def test_logged_depth_is_the_prediction_in_catalog_orientation() -> None:
    """The pipelined mode rotates on the device: a portrait capture must log a 1920x1440 frame of the landscape prediction."""
    rotated, _, _ = _convert(True, seed=1, quarter_turns=1, unpaired=frozenset())
    landscape, _, _ = _convert(True, seed=1, quarter_turns=0, unpaired=frozenset())

    rotated_hw: np.ndarray = rotated.codes[0]
    landscape_hw: np.ndarray = landscape.codes[0]
    assert landscape_hw.shape == (1440, 1920)
    assert_array_equal(rotated_hw, np.rot90(landscape_hw, 1))


def test_prompt_millimetres_survive_the_metre_round_trip() -> None:
    """Every uint16 ARKit depth value fed to the network in float32 metres quantises back to itself."""
    from simplecv.ops.depth import quantize_depth_m_to_mm

    depth_mm: np.ndarray = np.arange(65536, dtype=np.uint16)
    depth_m: torch.Tensor = torch.from_numpy(depth_mm.astype(np.float32) / 1000.0)
    assert_array_equal(quantize_depth_m_to_mm(depth_m).numpy(), depth_mm)


@settings(max_examples=25, deadline=None)
@given(
    quarter_turns=st.integers(-1, 4),
    batch=st.integers(1, 3),
    out_h=st.integers(20, 90),
    out_w=st.integers(20, 90),
    seed=st.integers(0, 2**16),
)
def test_fast_path_batch_outputs_rotation_shape_and_range(quarter_turns: int, batch: int, out_h: int, out_w: int, seed: int) -> None:
    """Device rotation equals np.rot90 of the landscape result, fusion depth stays landscape at the network size, and the
    full-resolution depth never leaves the network output's millimetre range (upsampling cannot invent depth)."""
    from rerun_prompt_da.apis.arkitscenes_shared import run_promptda_batch

    rng: np.random.Generator = np.random.default_rng(seed)
    rgb: torch.Tensor = torch.from_numpy(rng.integers(0, 256, size=(batch, out_h, out_w, 3), dtype=np.uint8))
    prompt: torch.Tensor = torch.from_numpy(rng.uniform(0.3, 4.0, size=(batch, 192, 256)).astype(np.float32))
    predictor = PromptDAPredictor(runtime=_ImageAwareRuntime())

    full_mm, network_mm = run_promptda_batch(predictor, rgb, prompt, (out_h, out_w), catalog_quarter_turns=quarter_turns, device="cpu")
    landscape_mm, landscape_network_mm = run_promptda_batch(predictor, rgb, prompt, (out_h, out_w), device="cpu")

    assert full_mm.dtype == network_mm.dtype == np.uint16
    assert landscape_mm.shape == (batch, out_h, out_w)
    assert network_mm.shape == (batch, *_NETWORK_HW)
    assert_array_equal(full_mm, np.rot90(landscape_mm, quarter_turns, axes=(1, 2)))
    assert_array_equal(network_mm, landscape_network_mm)
    for frame in range(batch):
        assert int(landscape_mm[frame].min()) >= int(network_mm[frame].min()) - 1
        assert int(landscape_mm[frame].max()) <= int(network_mm[frame].max()) + 1


# --- the depth video the raw layer writes --------------------------------------------------------------------------

_HALF_STEP_MM: float = 3.0
"""Half of the layer's 6 mm code step: the most a code can move a depth before the codec."""
_LAST_CODE_MM: int = 1023 * 6
"""Depth of the top code; deeper depth saturates there."""
_FLOAT32_MM: float = 1e-3
"""Rounding of the reader's float32 metres (code / meter), in millimetres."""


def _stored_depth_mm(depth_mm_hw: np.ndarray) -> np.ndarray:
    """Depth as a reader of the raw layer gets it before the codec: the codes the layer queues, divided by the meter it writes."""
    from arkitscenes_download.paths import DEPTH_METER
    from simplecv.depth_video import depth_meters

    depth_video = PromptDADepthVideo(rr.RecordingStream("arkitscenes", send_properties=False), entity=DEPTH_PROMPTDA_RAW)
    depth_video.add(0, depth_mm_hw)
    return depth_meters(depth_video.codes[0], DEPTH_METER) * np.float32(1000.0)


@settings(max_examples=50, deadline=None)
@given(depth_mm=st.lists(st.integers(1, _LAST_CODE_MM + 3), min_size=1, max_size=64))
def test_depth_in_range_survives_the_codes_within_half_a_step(depth_mm: list[int]) -> None:
    """Every depth up to the top code reads back within 3 mm (half the 6 mm step) through the meter the layer writes."""
    depth_hw: np.ndarray = np.asarray(depth_mm, dtype=np.uint16).reshape(1, -1)
    assert np.abs(_stored_depth_mm(depth_hw) - depth_hw).max() <= _HALF_STEP_MM + _FLOAT32_MM


def test_no_depth_stays_no_depth() -> None:
    """Zero is the layer's hole: it reads back as zero, and every depth of 4 mm or more reads back as depth."""
    depth_hw: np.ndarray = np.arange(0, 7000, dtype=np.uint16).reshape(1, -1)
    stored_hw: np.ndarray = _stored_depth_mm(depth_hw)
    assert stored_hw[0, 0] == 0.0
    assert (stored_hw[0, 4:] > 0.0).all()


@settings(max_examples=25, deadline=None)
@given(depth_mm=st.lists(st.integers(_LAST_CODE_MM + 4, 65535), min_size=1, max_size=64))
def test_depth_beyond_the_top_code_saturates_there(depth_mm: list[int]) -> None:
    """Depth past 6.138 m is stored as the top code (saturation), never as a hole or a wrapped small depth."""
    stored_hw: np.ndarray = _stored_depth_mm(np.asarray(depth_mm, dtype=np.uint16).reshape(1, -1))
    assert np.abs(stored_hw - _LAST_CODE_MM).max() <= _FLOAT32_MM


def _room_depth_mm(frame: int) -> np.ndarray:
    """A 1920x1440 (portrait) depth of a slanted wall 1.5-3.5 m away with a box 0.8 m in front of it, drifting per frame."""
    y, x = np.mgrid[0:1920, 0:1440].astype(np.float32)
    depth_mm: np.ndarray = 1500.0 + 1.0 * x + 0.3 * y + 15.0 * frame
    box: np.ndarray = (np.abs(x - 600.0 - 8.0 * frame) < 250.0) & (np.abs(y - 900.0) < 300.0)
    depth_mm[box] -= 800.0
    return np.rint(depth_mm).astype(np.uint16)


@pytest.mark.integration
def test_written_depth_video_decodes_back_to_the_depth_it_was_handed(tmp_path: Path) -> None:
    """The raw layer's AV1 stream decodes to the depth convert_frames hands it (the unit tests above prove what that is):
    same times, error within the code step plus the codec's: median <= 3 mm, p99 <= 7 mm (against the old PNG layer on
    capture 47670311 the AV1 output measured median 2 / p99 7 mm for a 336x448 student's depth and 2 / 9 mm for ViT-L's)."""
    from simplecv.depth_video import depth_meters, iter_depth_codes, read_depth_video
    from simplecv.nvenc import require_av1_nvenc, resolve_ffmpeg

    try:
        require_av1_nvenc(resolve_ffmpeg())
    except (FileNotFoundError, RuntimeError) as error:
        pytest.skip(f"no av1_nvenc ffmpeg: {error}")

    times_ns: list[int] = [100_000_000 * frame + 7 for frame in range(23)]  # more than two GOPs of 10
    frames_mm: list[np.ndarray] = [_room_depth_mm(frame) for frame in range(len(times_ns))]
    rrd_path: Path = tmp_path / "promptda_raw.rrd"
    with rr.RecordingStream("arkitscenes", recording_id="av1", send_properties=False) as recording:
        recording.save(rrd_path)
        depth_video = PromptDADepthVideo(recording, entity=DEPTH_PROMPTDA_RAW)
        for time_ns, depth_hw in zip(times_ns, frames_mm, strict=True):
            depth_video.add(time_ns, depth_hw)
        depth_video.flush()

    written = read_depth_video(rrd_path, DEPTH_PROMPTDA_RAW)
    decoded_mm: np.ndarray = np.stack([depth_meters(codes, written.meter) for codes in iter_depth_codes(written.samples)]) * np.float32(1000.0)
    assert written.times_ns.tolist() == times_ns
    assert decoded_mm.shape == (len(times_ns), 1920, 1440)
    error_mm: np.ndarray = np.abs(decoded_mm - np.stack(frames_mm).astype(np.float32))
    assert np.median(error_mm) <= 3.0 and np.percentile(error_mm, 99) <= 7.0, (np.median(error_mm), np.percentile(error_mm, 99))
