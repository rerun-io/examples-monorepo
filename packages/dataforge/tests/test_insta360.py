"""The Insta360 dataset: the clips it finds and the clip converted into its layers (the device profiles and the frame-time
model are insta360-io's, tested in crates/insta360-io-core)."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import av
import numpy as np
import pyarrow as pa
import pytest
import rerun as rr
import rerun.chunk as rrc
from conftest import assert_raw_root_guarded, read_back, read_chunks, recording_properties, static_values
from jaxtyping import Float64, Int64, UInt8
from numpy import ndarray

FRAMES: int = 90
"""Framesets the asset tests convert: three seconds."""
MIN_PSNR_DB: float = 36.0
"""Floor for the first decoded panorama frame (RGB, 3840x1920) against the join at the default cq 34 (measured 37.4 dB on 2026-11-19)."""


def test_each_clip_in_the_root_is_one_sequence_and_an_empty_root_is_refused(tmp_path: Path) -> None:
    from dataforge.datasets.insta360 import ClipSource, Insta360Config

    (tmp_path / "VID_2.insv").write_bytes(b"")
    (tmp_path / "VID_1.insv").write_bytes(b"")
    (tmp_path / "VID_1.mp4").write_bytes(b"")
    found = Insta360Config(root=tmp_path).setup().discover()
    assert [(identity.recording_id, source) for identity, source in found] == [
        ("insta360__VID_1", ClipSource(tmp_path / "VID_1.insv")),
        ("insta360__VID_2", ClipSource(tmp_path / "VID_2.insv")),
    ]
    with pytest.raises(FileNotFoundError, match="no .insv clip"):
        Insta360Config(root=tmp_path / "empty").setup().download()


def test_a_two_file_clip_is_one_sequence_named_by_its_lens_0_file(tmp_path: Path) -> None:
    """An X3 / ONE X2 clip is a `_00_` and a `_10_` file; either opens the whole clip, so only the `_00_` one is a sequence.
    A `_10_` file without its partner stays a sequence, so converting it names the missing file."""
    from dataforge.datasets.insta360 import ClipSource, Insta360Config

    names: list[str] = ["VID_20231218_150323_00_022.insv", "VID_20231218_150323_10_022.insv", "VID_20261116_125200_00_003.insv", "VID_20231126_111301_10_004.insv"]
    for name in names:
        (tmp_path / name).write_bytes(b"")
    found = Insta360Config(root=tmp_path).setup().discover()
    assert [(identity.recording_id, source) for identity, source in found] == [
        ("insta360__VID_20231126_111301_10_004", ClipSource(tmp_path / "VID_20231126_111301_10_004.insv")),
        ("insta360__VID_20231218_150323_00_022", ClipSource(tmp_path / "VID_20231218_150323_00_022.insv")),
        ("insta360__VID_20261116_125200_00_003", ClipSource(tmp_path / "VID_20261116_125200_00_003.insv")),
    ]


def test_convert_refuses_an_output_root_beneath_the_raw_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataforge.datasets.insta360 import ClipSource

    assert_raw_root_guarded("insta360", ClipSource(tmp_path / "clip.insv"), tmp_path, monkeypatch)


# ── the clip ─────────────────────────────────────────────────────────────


class Converted(NamedTuple):
    """The first ``FRAMES`` framesets of the clip, converted under one output root."""

    clip: Path
    """The source clip."""
    root: Path
    """The output root."""
    targets: dict[str, Path]
    """Layer files by layer name; the panorama exists only once ``panorama_rrd`` ran."""


def convert_layers(clip: Path, output_root: Path, **layers: object) -> dict[str, Path]:
    """Convert the clip's first ``FRAMES`` framesets under ``output_root``: the base, and the layers ``Insta360Config`` options ask for."""
    from dataforge.datasets.insta360 import ClipSource, Insta360Config
    from dataforge.identity import SequenceIdentity

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("DATAFORGE_OUTPUT_ROOT", str(output_root))
        dataset = Insta360Config(root=clip.parent, frame_limit=FRAMES, **layers).setup()  # pyrefly: ignore[bad-argument-type]
        identity: SequenceIdentity = SequenceIdentity(dataset.config.name, (clip.stem,))
        dataset.convert(identity, ClipSource(clip), force=False)
        return dataset.targets(identity)


@pytest.fixture(scope="module")
def converted(insv_clip: Path, tmp_path_factory: pytest.TempPathFactory) -> Converted:
    """The base layer of the clip's first framesets (no GPU needed): a default conversion writes no panorama."""
    from dataforge.datasets.insta360 import PANORAMA_LAYER

    root: Path = tmp_path_factory.mktemp("insta360")
    targets: dict[str, Path] = convert_layers(insv_clip, root, panorama=False)
    assert not targets[PANORAMA_LAYER].exists()
    return Converted(insv_clip, root, targets)


@pytest.fixture(scope="module")
def panorama_rrd(converted: Converted, nvenc_ffmpeg: Path) -> Path:
    """The panorama layer added beside ``converted``'s base layer, which it leaves as written."""
    from dataforge import paths
    from dataforge.datasets.insta360 import PANORAMA_LAYER

    base_mtime_ns: int = converted.targets[paths.BASE_LAYER].stat().st_mtime_ns
    panorama: Path = convert_layers(converted.clip, converted.root, panorama=True)[PANORAMA_LAYER]
    assert converted.targets[paths.BASE_LAYER].stat().st_mtime_ns == base_mtime_ns
    return panorama


def video_times(rrd: Path, entity: str) -> Int64[ndarray, " n"]:
    """Sorted ``video_time`` of every ``VideoStream`` sample at ``entity``."""
    chunks: list[rrc.Chunk] = [chunk for chunk in read_chunks(rrd) if chunk.entity_path == entity and "VideoStream:sample" in chunk.to_record_batch().schema.names]
    return np.sort(np.concatenate([np.asarray(chunk.to_record_batch().column("video_time").cast(pa.int64())) for chunk in chunks]))


@pytest.mark.integration
def test_the_clip_converts_into_mei_cameras_on_the_imu_with_their_readout_and_exposure(converted: Converted) -> None:
    import insta360_io

    from dataforge import paths, schema

    clip = insta360_io.InsvClip(str(converted.clip))
    store: rrc.ChunkStore = read_back(converted.targets[paths.BASE_LAYER])
    insta360: dict[str, object] = recording_properties(store, "insta360")
    assert sorted(insta360) == ["camera_type", "firmware", "pano_from_imu", "profile", "profile_version", "source_file"]
    assert (insta360["source_file"], insta360["firmware"], insta360["profile"], insta360["profile_version"]) == (converted.clip.name, clip.firmware, "x4-air", 1)
    assert recording_properties(store, "capture")["num_frames"] == FRAMES
    assert static_values(store, schema.rig_path(0))["reference"] == "imu_00"
    assert "applied_ns" not in static_values(store, schema.imu_path(0, 0))  # IMU metadata lives in its own layer
    metadata: dict[str, object] = static_values(read_back(converted.targets[paths.SENSOR_METADATA_LAYER]), schema.imu_path(0, 0))
    assert metadata["applied_ns"] == 0  # simplecv.ImuTimeShift
    assert metadata["rate_hz"] > 0.0  # pyrefly: ignore[unsupported-operation]
    assert clip.rolling_shutter_ms is not None
    frame_ns: Int64[ndarray, " n"] = video_times(converted.targets[paths.BASE_LAYER], schema.video_path(0, 0))
    assert frame_ns.size == FRAMES
    from dataforge.datasets.insta360_lens_video import LENS_MAX_SIZE

    width: int = insta360_io.InsvRig(str(converted.clip), 1).resolution[0]
    halvings: int = insta360_io.lens_halvings(width, LENS_MAX_SIZE)
    for cam, lens in enumerate(clip.lenses_v6):
        camera = insta360_io.halved_camera(lens.camera, halvings)
        node: dict[str, object] = static_values(store, schema.cam_path(0, cam))
        assert (node["name"], node["camera_model"], node["stream_id"]) == (f"lens{cam}", "mei_v6", f"track{clip.lens_track[cam]}")
        assert (node["video_codec"], node["stored_width"], node["source_width"]) == ("av1", width >> halvings, width)
        assert node["rolling_shutter_readout_s"] == pytest.approx(clip.rolling_shutter_ms * 1e-3)
        pinhole: dict[str, object] = static_values(store, schema.pinhole_path(0, cam))
        # exoego:v2 section 4: gamma rides in the coefficients, the Pinhole is the paraxial gamma / (1 + xi).
        assert pinhole["simplecv.components.DistortionModel"] == "mei_v6_unified"
        coefficients: list[float] = [camera.fx, camera.fy, *camera.coefficients]
        np.testing.assert_allclose(np.asarray(pinhole["simplecv.components.DistortionCoefficients"], dtype=np.float64), coefficients, rtol=1e-7)  # stored as float32
        fx, fy = camera.fx / (1.0 + camera.coefficients[0]), camera.fy / (1.0 + camera.coefficients[0])
        np.testing.assert_allclose(np.asarray(pinhole["image_from_camera"], dtype=np.float64), [fx, 0.0, 0.0, 0.0, fy, 0.0, camera.cx, camera.cy, 1.0], rtol=1e-7)
        np.testing.assert_array_equal(video_times(converted.targets[paths.BASE_LAYER], schema.video_path(0, cam)), frame_ns)
        exposure: pa.Table = store.reader(index=schema.TIMELINE, contents=f"{schema.cam_path(0, cam)}/exposure").to_arrow_table()
        assert exposure.num_rows == FRAMES


@pytest.mark.integration
def test_a_clip_without_a_profile_converts_without_a_rig_reference_or_imu_noise(insv_x3_clip: Path, tmp_path: Path) -> None:
    """The base of an unprofiled body names no rig reference and carries no IMU noise model, so slam-rs refuses it."""
    from dataforge import paths, schema

    targets: dict[str, Path] = convert_layers(insv_x3_clip, tmp_path, panorama=False)
    store: rrc.ChunkStore = read_back(targets[paths.BASE_LAYER])
    assert "reference" not in static_values(store, schema.rig_path(0))
    assert not any(key.startswith("ImuCalibration") or "noise" in key for key in static_values(store, schema.imu_path(0, 0)))
    assert not targets[paths.SENSOR_METADATA_LAYER].exists()  # no noise model, so no sensor_metadata layer
    assert recording_properties(store, "insta360")["profile"] == "none"


@pytest.mark.integration
def test_the_cpu_lens_decoder_decodes_both_lenses_of_an_h264_body(insv_x3_clip: Path) -> None:
    """The X3 records H.264: the PyAV lens decoder (the cpu panorama and cube) follows the clip's codec."""
    import insta360_io

    from dataforge.datasets.insta360_lens_video import rgb_frames

    rig = insta360_io.InsvRig(str(insv_x3_clip), 30)
    width, height = rig.resolution
    for lens in range(2):
        shapes = [frame.shape for frame in rgb_frames(rig, lens, np.arange(30, dtype=np.int64), threads=1)]
        assert shapes == [(height, width, 3)] * 30


@pytest.mark.integration
@pytest.mark.parametrize("stride", [1, 7])
def test_the_cube_lens_decoder_reads_an_h264_body_on_nvdec_as_pyav_does(insv_x3_clip: Path, stride: int) -> None:
    """The X3 (H.264, a GOP of 16, its lenses in two files) in batches of 5: at stride 1 batches span decode runs (eight
    GOPs each), at stride 7 several GOPs."""
    import insta360_io
    import torch

    from dataforge.datasets.insta360_lens_video import lens_pictures

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    rig = insta360_io.InsvRig(str(insv_x3_clip), 120)
    indices: Int64[ndarray, " k"] = np.arange(0, 120, stride, dtype=np.int64)
    pairs = {device: list(lens_pictures(rig, indices, torch.device(device), batch=5, threads=4)) for device in ("cuda", "cpu")}
    for lens in range(2):
        cuda, cpu = (torch.cat([pair[lens] for pair in pairs[device]]).cpu().numpy().astype(np.int16) for device in ("cuda", "cpu"))
        assert cuda.shape == (indices.size, 3, rig.resolution[1], rig.resolution[0])
        assert np.abs(cuda - cpu).max() <= 1, f"lens {lens}"


@pytest.mark.golden
def test_the_lenses_sit_33_3_mm_apart_along_the_lens_axis_with_the_factory_focal(converted: Converted) -> None:
    """Rig frame = IMU: lens 1 sits 33.29 mm behind lens 0 along +y_imu (V6 string), lens 0 looks along z_P = -y_imu."""
    from dataforge import paths, schema

    store: rrc.ChunkStore = read_back(converted.targets[paths.BASE_LAYER])
    centres: list[Float64[ndarray, "3"]] = []
    from dataforge.datasets.insta360 import cameras_from_recording

    scale: float = 1920.0 / cameras_from_recording(converted.targets[paths.BASE_LAYER]).size[0]  # the factory focal at 1920
    for cam, focal in enumerate((1835.37, 1848.94)):
        transform: dict[str, object] = static_values(store, schema.cam_path(0, cam))
        cam_R_imu: Float64[ndarray, "3 3"] = np.asarray(transform["mat3x3"], dtype=np.float64).reshape(3, 3).T  # column-major
        centres.append(-cam_R_imu.T @ np.asarray(transform["translation"], dtype=np.float64))
        if cam == 0:
            assert cam_R_imu[2] @ np.array([0.0, -1.0, 0.0]) == pytest.approx(1.0, abs=1e-3)
        # The factory focal is the Mei gamma, the first distortion coefficient (the Pinhole holds the paraxial gamma / (1 + xi)).
        coefficients: list[float] = static_values(store, schema.pinhole_path(0, cam))["simplecv.components.DistortionCoefficients"]  # pyrefly: ignore[bad-assignment]
        assert coefficients[0] * scale == pytest.approx(focal, abs=0.1)
    baseline: Float64[ndarray, "3"] = centres[1] - centres[0]
    assert np.linalg.norm(baseline) == pytest.approx(0.03329, abs=1e-4)
    assert baseline[1] > 0.99 * np.linalg.norm(baseline)


@pytest.mark.integration
def test_the_panorama_layer_is_av1_on_the_base_frame_times(converted: Converted, panorama_rrd: Path) -> None:
    from dataforge import paths, schema
    from dataforge.datasets.insta360 import PANO_ENTITY

    assert rrc.RrdReader(panorama_rrd).recordings() == rrc.RrdReader(converted.targets[paths.BASE_LAYER]).recordings()
    pano: list[rrc.Chunk] = [chunk for chunk in read_chunks(panorama_rrd) if chunk.entity_path == PANO_ENTITY]
    codecs: list[int] = [
        value
        for chunk in pano
        if "VideoStream:codec" in chunk.to_record_batch().schema.names
        for value in chunk.to_record_batch().column("VideoStream:codec").flatten().to_pylist()
    ]
    assert codecs == [rr.VideoCodec.AV1.value]
    np.testing.assert_array_equal(video_times(panorama_rrd, PANO_ENTITY), video_times(converted.targets[paths.BASE_LAYER], schema.video_path(0, 0)))


@pytest.mark.golden
def test_the_first_panorama_frame_is_the_flow_seam_join_within_36_db(converted: Converted, panorama_rrd: Path) -> None:
    import torch

    from dataforge import paths
    from dataforge.datasets.insta360 import PANO_ENTITY, cameras_from_recording
    from dataforge.datasets.insta360_lens_video import lens_pictures, read_base_lens_videos
    from dataforge.datasets.insta360_panorama import SEAM_BAND_DEG, PanoramaJoin, default_panorama_width, panorama_table

    # Only the first sample (a keyframe) is decoded: the whole layer at 3840x1920 RGB would hold about 2 GB.
    chunks: list[rrc.Chunk] = [c for c in read_chunks(panorama_rrd) if c.entity_path == PANO_ENTITY and "VideoStream:sample" in c.to_record_batch().schema.names]
    first: bytes = min(
        (int(time), bytes(sample[0]))
        for chunk in chunks
        for time, sample in zip(
            chunk.to_record_batch().column("video_time").cast(pa.int64()).to_pylist(), chunk.to_record_batch().column("VideoStream:sample").to_pylist(), strict=True
        )
    )[1]
    decoder = av.CodecContext.create("libdav1d", "r")
    decoded: UInt8[ndarray, "h w 3"] = (decoder.decode(av.Packet(first)) + decoder.decode(None))[0].to_ndarray(format="rgb24")  # pyrefly: ignore[missing-attribute]
    assert decoded.shape == (1920, 3840, 3)
    source = read_base_lens_videos(converted.targets[paths.BASE_LAYER])  # the pixels the layer reads
    lenses = cameras_from_recording(converted.targets[paths.BASE_LAYER])
    table = panorama_table(lenses.cameras, lenses.lens1_from_lens0, lenses.size, default_panorama_width(lenses.size[0]), SEAM_BAND_DEG)
    join = PanoramaJoin(table, lenses.size, torch.device("cuda"))
    try:
        lens0, lens1 = next(lens_pictures(source, np.zeros(1, dtype=np.int64), torch.device("cuda"), batch=1, threads=1))
        expected: UInt8[ndarray, "h w 3"] = join.panoramas(lens0, lens1)[0].permute(1, 2, 0).cpu().numpy()
    finally:
        join.close()
    mse: float = float(np.mean((decoded.astype(np.float64) - expected.astype(np.float64)) ** 2))
    psnr: float = 10.0 * np.log10(255.0**2 / mse)
    print(f"first panorama frame PSNR {psnr:.2f} dB")
    assert psnr > MIN_PSNR_DB


@pytest.mark.integration
def test_the_x5_base_stores_each_lens_as_1920_av1_of_that_lens(insv_x5_clip: Path, tmp_path: Path) -> None:
    """The X5's 3840 lenses stored halved: each base video is its own lens box-filtered (within the AV1 band) and not
    the other lens, whichever track holds it (lens 0 is the clip's second track)."""
    import insta360_io
    import torch

    from dataforge import paths
    from dataforge.datasets.insta360 import cameras_from_recording
    from dataforge.datasets.insta360_lens_video import lens_pictures, read_base_lens_videos

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    base: Path = convert_layers(insv_x5_clip, tmp_path, panorama=False)[paths.BASE_LAYER]
    assert cameras_from_recording(base).size == (1920, 1920)
    rig = insta360_io.InsvRig(str(insv_x5_clip), 1)
    first = np.zeros(1, dtype=np.int64)
    cuda = torch.device("cuda")
    clip = [torch.nn.functional.avg_pool2d(lens.float(), 2)[0] for lens in next(lens_pictures(rig, first, cuda, batch=1, threads=1))]
    stored = [lens.float()[0] for lens in next(lens_pictures(read_base_lens_videos(base), first, cuda, batch=1, threads=1))]
    psnr = [[float(10.0 * torch.log10(255.0**2 / torch.mean((stored[a] - clip[b]) ** 2))) for b in range(2)] for a in range(2)]
    print(f"stored lens vs halved clip lens PSNR (rows: stored cam_00, cam_01): {psnr}")
    for lens in range(2):
        assert psnr[lens][lens] > 30.0 and psnr[lens][lens] > psnr[lens][1 - lens] + 6.0


def decoded_rgb(rrd: Path, entity: str) -> UInt8[ndarray, "k h w 3"]:
    """Every ``VideoStream`` sample at ``entity``, in time order, decoded (libdav1d) to RGB."""
    rows: list[tuple[int, bytes]] = []
    for chunk in read_chunks(rrd):
        batch = chunk.to_record_batch()
        if chunk.entity_path == entity and "VideoStream:sample" in batch.schema.names:
            times: list[int] = batch.column("video_time").cast(pa.int64()).to_pylist()
            rows += [(t, bytes(sample[0])) for t, sample in zip(times, batch.column("VideoStream:sample").to_pylist(), strict=True)]
    decoder = av.CodecContext.create("libdav1d", "r")
    assert isinstance(decoder, av.video.codeccontext.VideoCodecContext)  # narrows the type under every PyAV stub version
    frames = [frame for _, sample in sorted(rows) for frame in decoder.decode(av.Packet(sample))] + list(decoder.decode(None))
    return np.stack([frame.to_ndarray(format="rgb24") for frame in frames])  # pyrefly: ignore[missing-attribute]


@pytest.mark.integration
def test_the_cube_layer_on_cuda_is_the_cpu_layer_within_the_nvenc_band(insv_clip: Path, nvenc_ffmpeg: Path, tmp_path: Path) -> None:
    """Every tenth frameset of the first ``FRAMES``: six face videos on the base's stamps, CUDA and CPU within 40 dB."""
    import torch

    from dataforge import paths, schema
    from dataforge.datasets.insta360 import CUBE_LAYER, FACE_CAMS

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    layers: dict[str, dict[str, Path]] = {device: convert_layers(insv_clip, tmp_path / device, cube=True, cube_device=device) for device in ("cuda", "cpu")}
    stamps: Int64[ndarray, " k"] = video_times(layers["cuda"][paths.BASE_LAYER], schema.video_path(0, 0))[::10]
    for cam in FACE_CAMS:
        entity: str = schema.video_path(0, cam)
        np.testing.assert_array_equal(video_times(layers["cuda"][CUBE_LAYER], entity), stamps)
        np.testing.assert_array_equal(video_times(layers["cpu"][CUBE_LAYER], entity), stamps)
        cuda, cpu = (decoded_rgb(layers[device][CUBE_LAYER], entity) for device in ("cuda", "cpu"))
        assert cuda.shape == cpu.shape == (stamps.size, 800, 800, 3)
        mse: float = float(np.mean((cuda.astype(np.float64) - cpu.astype(np.float64)) ** 2))
        assert 10.0 * np.log10(255.0**2 / mse) > 40.0, f"cam_{cam:02d}"


@pytest.mark.integration
def test_the_cube_view_layer_holds_the_six_faces_on_every_base_stamp_beside_the_analysis_faces(insv_clip: Path, tmp_path: Path) -> None:
    """``--cube --cube-view``: ``video`` on every ``stride``-th stamp, ``video_view`` on every stamp up to the last analysis
    face, the same faces at the same size; with ``cube_max_framesets`` the viewing faces end at the last analysis face too."""
    import torch

    from dataforge import paths, schema
    from dataforge.datasets import insta360_cube
    from dataforge.datasets.insta360 import CUBE_LAYER, CUBE_VIEW_LAYER, FACE_CAMS

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    for limit, root in ((None, tmp_path / "all"), (3, tmp_path / "pack")):
        targets: dict[str, Path] = convert_layers(insv_clip, root, cube=True, cube_view=True, cube_max_framesets=limit)
        stamps: Int64[ndarray, " n"] = video_times(targets[paths.BASE_LAYER], schema.video_path(0, 0))
        cube: dict[str, object] = recording_properties(read_back(targets[CUBE_LAYER]), "cube")
        assert cube["faces"] == [name for name, _ in insta360_cube.FACES], "readers take the face names from the cube property"
        stride, size = int(cube["stride"]), int(cube["face_size"])  # pyrefly: ignore[bad-argument-type]
        analysis: Int64[ndarray, " k"] = stamps[::stride][:limit]
        shown: Int64[ndarray, " m"] = stamps[stamps <= analysis[-1]]
        assert recording_properties(read_back(targets[CUBE_VIEW_LAYER]), "cube_view")["stride"] == 1
        for cam in FACE_CAMS:
            np.testing.assert_array_equal(video_times(targets[CUBE_LAYER], schema.video_path(0, cam)), analysis)
            np.testing.assert_array_equal(video_times(targets[CUBE_VIEW_LAYER], schema.video_view_path(0, cam)), shown)
            if limit is not None:
                continue
            view: UInt8[ndarray, "n h w 3"] = decoded_rgb(targets[CUBE_VIEW_LAYER], schema.video_view_path(0, cam))
            faces: UInt8[ndarray, "k h w 3"] = decoded_rgb(targets[CUBE_LAYER], schema.video_path(0, cam))
            assert view.shape == (shown.size, size, size, 3)
            mse: float = float(np.mean((view[::stride].astype(np.float64) - faces.astype(np.float64)) ** 2))
            assert 10.0 * np.log10(255.0**2 / mse) > 30.0, f"cam_{cam:02d}"


@pytest.mark.integration
def test_the_cube_layer_without_nvenc_encodes_in_software_on_the_base_stamps(insv_clip: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The no-GPU lane: PyAV decode, OpenCV remap and SVT-AV1, six face videos on every tenth base stamp."""
    from dataforge import paths, schema
    from dataforge.datasets import insta360

    monkeypatch.setattr(insta360, "av1_nvenc_encodes", lambda: False)
    targets: dict[str, Path] = convert_layers(insv_clip, tmp_path, cube=True, cube_device="cpu")
    stamps: Int64[ndarray, " k"] = video_times(targets[paths.BASE_LAYER], schema.video_path(0, 0))[::10]
    for cam in insta360.FACE_CAMS:
        entity: str = schema.video_path(0, cam)
        np.testing.assert_array_equal(video_times(targets[insta360.CUBE_LAYER], entity), stamps)
        assert decoded_rgb(targets[insta360.CUBE_LAYER], entity).shape == (stamps.size, 800, 800, 3)


def test_layer_device_without_cuda_is_an_error_not_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no device configured a layer runs on CUDA; without CUDA that is a named error, never a silent CPU run."""
    import simplecv.catalog_video_reader as reader
    import torch

    from dataforge.datasets.insta360 import layer_device

    reader.nvdec_unavailable_reason.cache_clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    try:
        with pytest.raises(ValueError, match="torch sees no CUDA device"):
            layer_device(None)
        assert layer_device("cpu") == torch.device("cpu")  # the CPU only when asked for
    finally:
        reader.nvdec_unavailable_reason.cache_clear()
