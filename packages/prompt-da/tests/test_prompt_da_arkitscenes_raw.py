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

import pyarrow as pa  # noqa: E402
import rerun as rr  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from dataforge.datasets.arkitscenes_rig import Intrinsics as TimedIntrinsics  # noqa: E402
from dataforge.datasets.arkitscenes_rig import Trajectory  # noqa: E402
from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402
from monopriors.models.depth_completion.prompt_da import PromptDAPredictor  # noqa: E402
from rerun.chunk import RrdReader  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from trtkit import RuntimeSpec, TensorSpec  # noqa: E402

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


def _logged_depth(rrd_path: Path) -> list[tuple[int, bytes]]:
    """Return (video time in ns, PNG bytes) of every logged depth image, in log order."""
    reader: RrdReader = RrdReader(rrd_path)
    logged: list[tuple[int, bytes]] = []
    for chunk in reader.stream(store=reader.recordings()[0]).to_chunks():
        if str(chunk.entity_path) != f"/{DEPTH_PROMPTDA_RAW}":
            continue
        batch: pa.RecordBatch = chunk.to_record_batch()
        times: list[int] = batch.column("video_time").cast(pa.int64()).to_pylist()
        blobs: pa.Array = batch.column("EncodedDepthImage:blob").flatten()
        logged.extend((time_ns, blob.values.to_numpy(zero_copy_only=False).tobytes()) for time_ns, blob in zip(times, blobs, strict=True))
    return logged


def _convert(tmp_path: Path, name: str, pipelined: bool, seed: int, quarter_turns: int, unpaired: frozenset[int]) -> tuple[list[tuple[int, bytes]], _RecordingFuser, int]:
    """Run convert_frames over 3 chunks of 3 frames in one mode; return logged depth, the fuser, and the inferred count."""
    frames: int = 12
    wide_drop: int = 2
    chunks: list[list[int]] = [list(range(wide_drop + start, min(frames, wide_drop + start + 3))) for start in range(0, 9, 3)]
    config = PDAArkitScenesRawConfig(pipelined=pipelined, batch_size=3, encode_workers=3, prefetch_batches=1)
    fuser = _RecordingFuser()
    rrd_path: Path = tmp_path / f"{name}.rrd"
    with rr.RecordingStream("arkitscenes", recording_id=name, send_properties=False) as recording:
        recording.save(rrd_path)
        stats = convert_frames(
            chunks,
            _synthetic_loader_factory(seed, unpaired),
            PromptDAPredictor(runtime=_ImageAwareRuntime()),
            _synthetic_segment(seed, quarter_turns, frames, wide_drop),
            fuser,
            recording,
            config,
            compute_device="cpu",
        )
    return _logged_depth(rrd_path), fuser, stats.inferred_frames


@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])
@given(
    seed=st.integers(0, 2**16),
    quarter_turns=st.integers(0, 3),
    unpaired=st.frozensets(st.integers(2, 10), max_size=4),
)
def test_pipelined_conversion_logs_and_fuses_exactly_what_the_serial_one_does(
    tmp_path_factory: pytest.TempPathFactory, seed: int, quarter_turns: int, unpaired: frozenset[int]
) -> None:
    """Same depth PNG bytes at the same times in the same order and the same fusion inputs in the same order."""
    tmp_path: Path = tmp_path_factory.mktemp("convert")
    serial_depth, serial_fuser, serial_count = _convert(tmp_path, "serial", False, seed, quarter_turns, unpaired)
    piped_depth, piped_fuser, piped_count = _convert(tmp_path, "pipelined", True, seed, quarter_turns, unpaired)

    expected_frames: int = 9 - len(unpaired & set(range(2, 11)))
    assert serial_count == piped_count == expected_frames == len(serial_depth)
    assert piped_depth == serial_depth
    assert len(piped_fuser.inputs) == len(serial_fuser.inputs) == expected_frames
    for piped_frame, serial_frame in zip(piped_fuser.inputs, serial_fuser.inputs, strict=True):
        for piped_array, serial_array in zip(piped_frame, serial_frame, strict=True):
            assert_array_equal(piped_array, serial_array)
    # One fusion worker at most: the TSDF volume is not thread-safe and integration order shapes the mesh.
    assert len(piped_fuser.threads) <= 1


def test_logged_depth_is_the_prediction_in_catalog_orientation(tmp_path: Path) -> None:
    """The pipelined mode rotates on the device: a portrait capture must log a 1920x1440 PNG of the landscape prediction."""
    import depth_png

    depth, _, _ = _convert(tmp_path, "rotated", True, seed=1, quarter_turns=1, unpaired=frozenset())
    landscape, _, _ = _convert(tmp_path, "landscape", True, seed=1, quarter_turns=0, unpaired=frozenset())

    rotated_hw: np.ndarray = depth_png.decode(depth[0][1])
    landscape_hw: np.ndarray = depth_png.decode(landscape[0][1])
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
