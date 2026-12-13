"""ARKitScenes on the hard-case capture 47332195: its wide track hides a pre-roll frame behind the MOV edit list, and its
wide lens polynomial moves with focus. Skips without the capture under ``<DATAFORGE_RAW_ROOT>/arkitscenes``."""

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
import rerun as rr
from conftest import raw_asset
from rerun.chunk import RrdReader
from rerun.experimental import Mp4Reader

from dataforge import paths, preview
from dataforge.datasets.arkitscenes_clock import clamped_to_epoch
from dataforge.datasets.arkitscenes_gt import PlyMesh, read_ply_mesh
from dataforge.datasets.arkitscenes_metadata import decode_camera_distortions
from dataforge.datasets.arkitscenes_mov import prepare_video_track
from dataforge.video_encoding import AV1_GOP

pytestmark = pytest.mark.integration

VIDEO_ID: str = "47332195"


def capture_dir() -> Path:
    """The capture folder, or a skip naming its MOV."""
    folder: Path = paths.raw_root() / "arkitscenes" / "Training" / VIDEO_ID
    raw_asset(f"ARKitScenes capture {VIDEO_ID}", folder / f"{VIDEO_ID}.mov")
    return folder


def test_prepared_track_is_av1_without_reordering_and_keeps_every_source_frame(nvenc_ffmpeg: Path, tmp_path: Path) -> None:
    """The encoded ultrawide track holds one AV1 sample per source frame, in order, with no B-frames and dataforge's GOP."""
    video = prepare_video_track(capture_dir() / f"{VIDEO_ID}.mov", 2, tmp_path / "ultrawide.mp4")
    info = Mp4Reader(video.path).info()
    assert info.codec == rr.VideoCodec.AV1
    assert not info.has_b_frames
    assert info.gop_size_max == AV1_GOP  # NVENC's default is 250 frames: 25 s of 10 Hz ultrawide per seek
    assert info.num_frames == 1080
    assert len(video.frame_pts_s) == 1080
    assert (np.diff(video.frame_pts_s) > 0.0).all()


def test_trim_counts_the_hidden_preroll_and_keeps_the_right_first_image(nvenc_ffmpeg: Path, tmp_path: Path) -> None:
    """The wide track starts with a -1/60 s pre-roll frame the MOV edit list hides from the decoder.

    Dropping two leading packets (the hidden one plus one shown frame) must start the encode on the source frame at
    1/60 s: the encoded first image is closest to that source frame, not to its neighbours.
    """
    mov_path: Path = capture_dir() / f"{VIDEO_ID}.mov"

    def gray_frames(input_args: list[str], count: int) -> list[np.ndarray]:
        raw: bytes = subprocess.run(
            [str(nvenc_ffmpeg), "-v", "error", *input_args, "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "gray", "-"], check=True, capture_output=True
        ).stdout
        return [np.frombuffer(raw[i * 1920 * 1440 : (i + 1) * 1920 * 1440], np.uint8).reshape(1440, 1920).astype(np.float32) for i in range(count)]

    video = prepare_video_track(mov_path, 0, tmp_path / "wide.mp4", 0, drop_leading=2)
    assert float(video.frame_pts_s[0]) == pytest.approx(1.0 / 60.0, abs=1e-9)
    encoded_first: np.ndarray = gray_frames(["-i", str(video.path)], 1)[0]
    shown: list[np.ndarray] = gray_frames(["-noautorotate", "-i", str(mov_path), "-map", "0:0"], 3)  # pts 0, 1/60, 2/60
    differences: list[float] = [float(np.abs(encoded_first - frame).mean()) for frame in shown]
    assert int(np.argmin(differences)) == 1, f"mean abs difference to source frames at 0, 1/60, 2/60 s: {differences}"


def test_the_wide_video_keeps_the_frames_read_capture_counts(nvenc_ffmpeg: Path, tmp_path: Path) -> None:
    """``read_capture`` counts the wide frames without transcoding (``frame_index`` and the depth layer use them); the
    transcode that drops the pre-epoch frames, the hidden pre-roll included, keeps exactly those."""
    from dataforge.datasets.arkitscenes_cdn import load_metadata
    from dataforge.datasets.arkitscenes_source import Capture, read_capture

    folder: Path = capture_dir()
    metadata = load_metadata(raw_asset("ARKitScenes metadata.csv", folder.parents[1] / "metadata.csv"))[VIDEO_ID]
    capture: Capture = read_capture(folder, metadata)
    video = prepare_video_track(capture.mov_path, 0, tmp_path / "wide.mp4", capture.quarter_turns, capture.wide_drop)
    np.testing.assert_array_equal(clamped_to_epoch(video.frame_pts_s + capture.alignment.offset_seconds, capture.epoch), capture.wide_frame_times_s)
    assert capture.wide_frame_times_s[0] == capture.epoch


def test_real_movie_has_sane_radial_lookup_tables() -> None:
    """Every per-frame calibration sample decodes: 8 finite coefficients, a center inside the frame, ordered times."""
    calibrations = decode_camera_distortions(capture_dir() / f"{VIDEO_ID}.mov")
    assert len(calibrations) >= 1
    for calibration in calibrations:
        assert len(calibration.timestamps) > 1
        assert calibration.coefficients.shape == (len(calibration.timestamps), 8)
        assert np.all(np.isfinite(calibration.coefficients))
        assert np.all(calibration.centers_xy >= 0.0)
        assert np.all(calibration.centers_xy <= calibration.reference_dimensions_wh)
        assert np.all(np.diff(calibration.timestamps) >= 0.0)


@dataclass
class Written:
    """One component column of a written layer: static or not, the timelines it sits on, its row count."""

    static: bool = False
    timelines: set[str] = field(default_factory=set)
    rows: int = 0


def written_columns(path: Path) -> dict[tuple[str, str], Written]:
    """(entity, component) -> what a layer file holds of it."""
    written: dict[tuple[str, str], Written] = {}
    for chunk in RrdReader(path).stream():
        batch = chunk.to_record_batch()
        timelines: set[str] = set(batch.schema.names) & {"video_time", "frame_index"}
        for name in batch.schema.names:
            if name in timelines or name.startswith("rerun."):
                continue
            column = written.setdefault((str(chunk.entity_path), name), Written())
            column.static |= chunk.is_static
            column.timelines |= timelines
            column.rows += batch.num_rows
    return written


@pytest.fixture(scope="module")
def layers(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[tuple[str, str], Written]]:
    """Every layer of the capture, written by the dataset's own ``convert`` into a fresh output root (the raw stays)."""
    from dataforge.datasets.arkitscenes import ArkitscenesConfig
    from dataforge.identity import SequenceIdentity
    from dataforge.video_encoding import require_av1_nvenc, resolve_ffmpeg

    folder: Path = capture_dir()
    raw_asset("ARKitScenes metadata.csv", folder.parents[1] / "metadata.csv")
    try:
        require_av1_nvenc(resolve_ffmpeg())
    except RuntimeError as error:
        pytest.skip(f"no AV1 NVENC: {error}")
    out: Path = tmp_path_factory.mktemp("rrd")
    dataset = ArkitscenesConfig(root=folder.parents[1], sequences=(VIDEO_ID,)).setup()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("DATAFORGE_OUTPUT_ROOT", str(out))
        dataset.convert(SequenceIdentity("arkitscenes", (VIDEO_ID,)), folder, force=False)
    return {layer: written_columns(out / layer / f"arkitscenes__{VIDEO_ID}.rrd") for layer in dataset.layers}


BOTH: set[str] = {"video_time", "frame_index"}


def test_the_base_layer_writes_what_ca1m_prompt_da_and_gauss_surf_read(layers: dict[str, dict[tuple[str, str], Written]]) -> None:
    """The columns the consumers name (``arkitscenes_download/paths.py``, ``gauss_surf/contracts.py``, the CA-1M base
    readers), static or temporal as they read them, on the timelines they query."""
    base = layers["base"]
    frames: int = layers["video_wide"]["/world/rig_00/cam_00/pinhole/video", "VideoStream:sample"].rows
    for component in ("Transform3D:translation", "Transform3D:quaternion"):
        assert not base["/world/rig_00", component].static and base["/world/rig_00", component].timelines == BOTH
        assert base["/world/rig_00", component].rows == frames, "world_T_rig at every wide frame"
        assert base["/world/rig_00/cam_01", component].static, "rig_T_cam of the ultrawide"
    assert base["/world/rig_00", "schema_version"].static
    for cam in ("cam_00", "cam_01"):
        pinhole: str = f"/world/rig_00/{cam}/pinhole"
        assert base[pinhole, "Pinhole:image_plane_distance"].static, "§6.2: the frustum depth is the static Pinhole"
        assert not base[pinhole, "Pinhole:resolution"].static, "§6.2: a static resolution makes a K-less pinhole on other timelines"
        assert base[pinhole, "Pinhole:image_from_camera"].timelines == BOTH, "§6.2: K per frame on both timelines"
        assert base[pinhole, "Pinhole:resolution"].timelines == BOTH, "§6.2: the resolution repeated on every K row"
        assert base[pinhole, "simplecv.components.DistortionModel"].static
        assert (pinhole, "simplecv.components.DistortionCoefficients") in base
    wide_k: Written = base["/world/rig_00/cam_00/pinhole", "Pinhole:image_from_camera"]
    assert frames - 30 <= wide_k.rows <= frames, "one K per wide frame (ARKit's pincams start a few frames late)"
    assert base["/world/rig_00/imu_00", "Transform3D:quaternion"].static, "rig_T_imu"
    assert not base["/world/rig_00/imu_00/accel", "Scalars:scalars"].static
    for name in ("uptime_epoch_seconds", "video_id", "num_frames", "orientation", "orientation_quarter_turns_ccw", "pose_source"):
        assert ("/__properties/capture", name) in base, name


def test_each_video_is_its_own_layer_at_the_camera_s_video_path_and_the_base_holds_none(
    layers: dict[str, dict[tuple[str, str], Written]],
) -> None:
    """Video is most of the bytes and rarely changes: metadata rewrites of the base must not move it."""
    assert not [key for key in layers["base"] if key[1].startswith("VideoStream:")], "the base holds no video"
    for layer, cam in (("video_wide", "cam_00"), ("video_ultrawide", "cam_01")):
        video: dict[tuple[str, str], Written] = layers[layer]
        path: str = f"/world/rig_00/{cam}/pinhole/video"
        assert {entity for entity, _ in video if not entity.startswith("/__properties")} == {path}, layer
        assert video[path, "VideoStream:codec"].static
        assert video[path, "VideoStream:sample"].timelines == BOTH and video[path, "VideoStream:is_keyframe"].timelines == BOTH
    assert layers["video_wide"]["/world/rig_00/cam_00/pinhole/video", "VideoStream:sample"].rows == layers["base"]["/world/rig_00", "Transform3D:translation"].rows, (
        "one sample per wide frame"
    )


def test_the_depth_and_gt_layers_write_the_depth_camera_mesh_and_boxes(layers: dict[str, dict[tuple[str, str], Written]]) -> None:
    """A dropped confidence column, timeline or static context leaves depth frames without labelled masks."""
    depth, gt = layers["depth"], layers["gt"]
    assert depth["/world/rig_00/cam_02", "kind"].static and depth["/world/rig_00/cam_02", "Transform3D:translation"].static
    assert depth["/world/rig_00/cam_02/pinhole", "Pinhole:image_from_camera"].timelines == BOTH
    samples: Written = depth["/world/rig_00/cam_02/pinhole/depth", "DepthVideoStream:sample"]
    assert samples.timelines == BOTH and depth["/world/rig_00/cam_02/pinhole/depth", "DepthVideoStream:is_keyframe"].rows == samples.rows
    assert depth["/world/rig_00/cam_02/pinhole/depth", "DepthVideoStream:meter"].static
    confidence: str = "/world/rig_00/cam_02/pinhole/confidence"
    assert depth[confidence, "AnnotationContext:context"].static
    for field_name in ("EncodedSegmentationImage:blob", "EncodedSegmentationImage:media_type"):
        assert depth[confidence, field_name].rows == samples.rows
        assert depth[confidence, field_name].timelines == BOTH
    assert gt["/world/gt/env_mesh", "Mesh3D:vertex_positions"].static
    assert gt["/world/gt/boxes", "Boxes3D:centers"].static and gt["/world/gt/boxes", "instance_id"].static


@pytest.mark.parametrize("video_id", ["47333219", "44796691"], ids=["median-mesh", "largest-mesh"])
def test_the_preview_copy_of_the_arkit_mesh_fits_the_budget_and_spans_the_scene(video_id: str) -> None:
    """Of the 11 validation captures, the median ARKit mesh (1.9 M triangles) and the largest (3.8 M). The decimated copy keeps
    the scene's extent: its box holds the box of the full mesh's vertices from 0.1 % to 99.9 % on each axis. Past that, a full
    box can reach up to 0.7 m further (47670311) through sparse scan fragments thinner than a cell, which clustering drops."""
    ply: Path = raw_asset(f"ARKitScenes mesh {video_id}", paths.raw_root() / "arkitscenes" / "Training" / video_id / f"{video_id}_3dod_mesh.ply")
    arkit: PlyMesh = read_ply_mesh(ply)
    small: preview.Mesh = preview.decimate_mesh(preview.Mesh(arkit.vertices, arkit.triangles.astype(np.uint32), arkit.colors))
    assert len(small.triangles) <= preview.MESH_TRIANGLES
    assert small.positions.nbytes + small.triangles.nbytes + (small.colors.nbytes if small.colors is not None else 0) <= 1_000_000
    assert (small.positions.min(axis=0) >= arkit.vertices.min(axis=0)).all() and (small.positions.max(axis=0) <= arkit.vertices.max(axis=0)).all()
    assert (small.positions.min(axis=0) <= np.quantile(arkit.vertices, 0.001, axis=0)).all()
    assert (small.positions.max(axis=0) >= np.quantile(arkit.vertices, 0.999, axis=0)).all()
