"""GSI RoboCap-10k: download and convert against a synthetic episode, and the blueprint against what the hand_mesh layer logs."""

import hashlib
import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rerun as rr
import rerun.blueprint as rrb
import rerun.chunk as rrc
from conftest import read_back, recording_properties, static_values
from jaxtyping import Float32, Float64
from numpy import ndarray
from scipy.spatial.transform import Rotation
from test_soma_x import FRAMES, hand_mesh_layer  # pyrefly: ignore[missing-import]

from dataforge import schema, soma_x, transports, writing
from dataforge.datasets.gsi_robocap import GsiRobocapConfig, GsiRobocapDataset
from dataforge.gsi.source import VIEWS


def test_every_3d_hand_entity_of_the_world_view_is_drawn_in_every_camera_pane(tmp_path: Path) -> None:
    drawn: set[str] = set()
    for chunk in rrc.RrdReader(hand_mesh_layer(tmp_path / "hand_mesh.rrd")).stream().to_chunks():
        names: list[str] = chunk.to_record_batch().schema.names
        if str(chunk.entity_path).startswith("/world/gt/hands/") and any(name.split(":")[-2:-1] in (["Mesh3D"], ["Points3D"]) for name in names):
            drawn.add(str(chunk.entity_path))
    assert drawn == {schema.hand_mesh_path(side) for side in ("left", "right")} | {soma_x.joints_path(side) for side in ("left", "right")}

    dataset = GsiRobocapConfig(root=tmp_path).setup()
    assert isinstance(dataset, GsiRobocapDataset)
    world, _captions, *panes = writing.blueprint_views(dataset.default_blueprint())
    assert isinstance(world, rrb.Spatial3DView) and "+ /world/**" in list(world.contents)  # type: ignore[arg-type]
    assert len(panes) == len(VIEWS)
    for pane in panes:
        assert isinstance(pane, rrb.Spatial2DView)
        assert drawn <= set(pane.contents), f"{pane.name} misses {sorted(drawn - set(pane.contents))}"  # type: ignore[arg-type]
        assert str(pane.name).endswith("SOMA-X hands (XLO)")


# ── Download and convert, against a synthetic one-file episode served over local HTTP ──

EPISODE: str = "ep_test0001"
T0_NS: int = 5_000_000_000
"""``capture_time`` of the first frame (GSI's device clock)."""
FRAME_NS: int = 33_333_333
UNITS: tuple[tuple[int, int, str, str, str], ...] = (
    (0, 2, "task_1", "Picks up a cup.", "Reaches for the cup."),
    (2, FRAMES, "task_1", "Picks up a cup.", "Lifts it."),
)
"""``(start_frame, end_frame, task_id, high_level_task, low_level_task)`` of each caption unit."""


def world_T_rig(frame: int) -> Float64[ndarray, "4 4"]:
    """A SLAM pose of GSI's rig frame that moves and turns."""
    pose: Float64[ndarray, "4 4"] = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("z", 10.0 * frame, degrees=True).as_matrix()
    pose[:3, 3] = [0.1 * frame, 0.02 * frame, 1.5]
    return pose


def view_pose(cam: int) -> Float64[ndarray, "4 4"]:
    """A view's shipped ``rig_T_cam`` (FLU to FLU): a yaw, a pitch and an offset that grow with the camera, so the later views see
    part of each hand off the image; left_front is the rig frame."""
    pose: Float64[ndarray, "4 4"] = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("zy", [12.0 * cam, -7.0 * cam], degrees=True).as_matrix()
    pose[:3, 3] = [0.01 * cam, 0.0, 0.0]
    return pose


def view_intrinsics(cam: int) -> Float64[ndarray, "3 3"]:
    """A view's shipped K; the focal length moves with the camera, so a swapped view shows."""
    return np.array([[500.0 + cam, 0.0, 960.0], [0.0, 501.0, 540.0], [0.0, 0.0, 1.0]])


def rig_keypoints(frame: int, side: int) -> Float32[ndarray, "21 3"]:
    """A hand's 21 joints in GSI's rig frame: half a metre ahead of left_front, one hand each side, moving with the frame."""
    wrist: Float64[ndarray, "3"] = np.array([0.5, 0.1 - 0.2 * side, -0.2 + 0.01 * frame])
    return (wrist + 0.004 * np.arange(21)[:, None]).astype(np.float32)


def unit_record(start: int, end: int, task: str, high: str, low: str) -> dict[str, object]:
    """One caption unit as GSI writes it (both in ``/captions`` and in the dense-caption JSON)."""
    return {
        "start_frame": start, "end_frame": end, "start_ns": T0_NS + start * FRAME_NS, "end_ns": T0_NS + end * FRAME_NS,
        "task_id": task, "low_level_task": low, "high_level_task": high,
    }  # fmt: skip


def episode_rrd(*, caption_drift: bool = False, dropout_frame: int | None = None) -> bytes:
    """A RoboCap-10k episode with the shipped layout (one file), the left hand unusable on frame 1; ``caption_drift`` makes
    ``/captions`` disagree with the dense units, ``dropout_frame`` leaves that frame without a SLAM pose, as some of GSI's episodes do."""
    recording = rr.RecordingStream("gsi-oss-six-view", recording_id=EPISODE, send_properties=False)
    stream = rr.binary_stream(recording)
    recording.log("/", rr.ViewCoordinates.FLU, static=True)
    recording.send_property(
        "episode",
        rr.AnyValues(episode_id=EPISODE, caption="A person picks up a cup.", n_frames=FRAMES, duration_s=0.1, start_ns=T0_NS, source_frame_start=100),
    )
    units: list[dict[str, object]] = [unit_record(*unit) for unit in UNITS]
    dense: dict[str, object] = {
        "schema": "oss-10k.dense_captions.v1", "episode_id": EPISODE, "n_frames": FRAMES, "episode_start_ns": T0_NS, "caption_mode": "full",
        "caption": "A person picks up a cup.", "scene": "A kitchen.", "tasks": [{"task_id": "task_1", "high_level_task": "Picks up a cup."}], "units": units,
    }  # fmt: skip
    recording.send_property("dense_captions", rr.AnyValues(json=[json.dumps(dense)], scene="A kitchen.", schema="oss-10k.dense_captions.v1"))
    side_k: dict[str, Float64[ndarray, "3 3"]] = {
        view: view_intrinsics(cam) for cam, view in enumerate(VIEWS)
    }
    recording.log(
        "/meta/calibration",
        rr.AnyValues(
            views=list(VIEWS), K=np.stack([side_k[view] for view in VIEWS]).reshape(-1), resolution=[1920, 1080] * len(VIEWS),
            left_side_T_cam_imu=np.eye(4).reshape(-1), right_side_T_cam_imu=np.eye(4).reshape(-1),
            left_side_timeshift_cam_imu=[0.01], right_side_timeshift_cam_imu=[0.02],
        ),
        static=True,
    )  # fmt: skip
    six_view: dict[str, object] = {
        "side_cameras": {
            view: {
                "intrinsics": [side_k[view][0, 0], side_k[view][1, 1], 960.0, 540.0],
                "T_cam_imu": np.eye(4).tolist(),
                "resolution": [1920, 1080],
                "timeshift_cam_imu": shift,
            }
            for view, shift in (("left_side", 0.01), ("right_side", 0.02))
        },
        "geometry": "undistorted_pinhole",
    }
    recording.log("/episode/calibration_six_view", rr.AnyValues(json=[json.dumps(six_view)]), static=True)
    provenance: dict[str, object] = {
        "manifest_record": {"release": "oss-10k/v1"},
        "files": {"hand/left_eye.mp4": {"sha256": "ab" * 32, "size_bytes": 10}},
        "converter": {"script": "sdk_to_rrd.py", "script_sha256": "cd" * 32},
    }
    recording.log("/episode/provenance", rr.AnyValues(json=[json.dumps(provenance)]), static=True)
    coverage: dict[str, object] = {
        "cover_frac": 1.0,
        "frames_with_pose": FRAMES,
        "frames_without_pose": 0,
        "n_gaps": 0,
        "gap_max_s": 0.0,
        "matched_frac": 1.0,
    }
    recording.log(
        "/slam/clip_manifest",
        rr.AnyValues(json=[json.dumps({"schema": "oss-10k.slam_clip.v1", "policy": "no snapping", "coverage": coverage})]),
        static=True,
    )
    recording.log("/slam/meta", rr.AnyValues(json=['{"method": "fake"}']), static=True)
    recording.log("/slam/path", rr.LineStrips3D([[[9.0, 9.0, 9.0], [9.0, 9.0, 9.1]]]), static=True)  # GSI's own path: not copied
    recording.log(
        "/meta/yield_index",
        rr.AnyValues(
            frame_idx=np.arange(FRAMES), t_ns=T0_NS + np.arange(FRAMES) * FRAME_NS, source_frame=100 + np.arange(FRAMES),
            left_usable=[frame != 1 for frame in range(FRAMES)], right_usable=[True] * FRAMES, gop=[33],
        ),
        static=True,
    )  # fmt: skip
    for cam, view in enumerate(VIEWS):
        recording.log(
            f"/camera/{view}",
            rr.Transform3D(mat3x3=view_pose(cam)[:3, :3], translation=view_pose(cam)[:3, 3]),
            static=True,
        )
        recording.log(
            f"/camera/{view}/image",
            rr.Pinhole(image_from_camera=side_k[view], resolution=[1920, 1080], camera_xyz=rr.ViewCoordinates.FLU, image_plane_distance=0.02),
            static=True,
        )
        recording.log(f"/camera/{view}/image", rr.VideoStream(codec=rr.VideoCodec.H265), static=True)
    for side in ("left", "right"):
        recording.log(f"/hand/{side}/keypoints3d", rr.Points3D.from_fields(class_ids=1, keypoint_ids=range(21), radii=0.006), static=True)
    for frame in range(FRAMES):
        recording.set_time("capture_time", duration=np.timedelta64(T0_NS + frame * FRAME_NS, "ns"))
        recording.set_time("frame", sequence=frame)
        recording.set_time("source_frame", sequence=100 + frame)
        for view in VIEWS:
            # GSI flags every sample, false on the non-key ones.
            recording.log(
                f"/camera/{view}/image", rr.VideoStream.from_fields(sample=b"\x00\x00\x00\x01" + bytes([frame]), is_keyframe=frame % 4 == 0)
            )
        pose: Float64[ndarray, "4 4"] = world_T_rig(frame)
        for entity in ("/slam/rig", "/camera", "/hand"):
            if frame != dropout_frame:
                recording.log(entity, rr.Transform3D(translation=pose[:3, 3], quaternion=Rotation.from_matrix(pose[:3, :3]).as_quat()))
        for side_index, side in enumerate(("left", "right")):
            wrist: Float64[ndarray, "3"] = np.array([0.5, 0.1 - 0.2 * side_index, -0.2 + 0.01 * frame])
            recording.log(f"/hand/{side}/keypoints3d", rr.Points3D.from_fields(positions=rig_keypoints(frame, side_index)))
            recording.log(
                f"/hand/{side}/mano",
                rr.AnyValues(
                    hand_pose=np.tile(np.eye(3).reshape(-1), 15), betas=np.zeros(10), global_orient=np.eye(3).reshape(-1), transl=wrist,
                    is_detected=[True], is_interpolated=[False], is_usable=[(side_index, frame) != (0, 1)],
                ),
            )  # fmt: skip
    for unit in units:
        recording.set_time("capture_time", duration=np.timedelta64(int(unit["start_ns"]), "ns"))  # type: ignore[call-overload]
        recording.set_time("frame", sequence=int(unit["start_frame"]))  # type: ignore[call-overload]
        fields: dict[str, object] = {name: [value] for name, value in unit.items()}
        if caption_drift:
            fields["low_level_task"] = ["something else"]
        recording.log("/captions", rr.AnyValues(**fields), rr.TextLog(str(unit["low_level_task"])))  # pyrefly: ignore[bad-argument-type]  # an unpacked str dict could, to pyrefly, fill drop_untyped_nones
    recording.flush()
    data: bytes | None = stream.read()
    assert data is not None
    return data


@dataclass
class PublicBucket:
    """RoboCap-10k's public bucket on loopback: ``RoboCap-10k/manifest.parquet`` and one rrd per episode, GET and HEAD."""

    root: Path
    url: str = ""
    served: list[str] = field(default_factory=list)


@pytest.fixture
def bucket(tmp_path: Path) -> Iterator[PublicBucket]:
    root: Path = tmp_path / "bucket"
    (root / "RoboCap-10k/episodes").mkdir(parents=True)
    data: bytes = episode_rrd()
    (root / f"RoboCap-10k/episodes/{EPISODE}.rrd").write_bytes(data)
    rows: dict[str, list[object]] = {
        "episode_id": [EPISODE, "ep_other"], "rrd_key": [f"RoboCap-10k/episodes/{EPISODE}.rrd", "RoboCap-10k/episodes/ep_other.rrd"],
        "rrd_bytes": [len(data), 1], "rrd_sha256": [hashlib.sha256(data).hexdigest(), "0" * 64], "duration_s": [0.1, 1.0],
        "task": ["Picks up a cup.", "Other."], "hf_shard": ["shard-0000", "shard-0001"], "hf_episode_index": [7, 8],
    }  # fmt: skip
    pq.write_table(pa.table(rows), root / "RoboCap-10k/manifest.parquet")
    served: PublicBucket = PublicBucket(root)

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, directory=str(root), **kwargs)  # type: ignore[arg-type]

        def do_GET(self) -> None:
            served.served.append(self.path.lstrip("/"))
            super().do_GET()

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server: ThreadingHTTPServer = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    served.url = f"http://127.0.0.1:{server.server_address[1]}"
    yield served
    server.shutdown()


def converted(bucket: PublicBucket, raw: Path, out: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Download and convert the test episode; its layer targets."""
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(out))
    dataset = GsiRobocapConfig(root=raw, url=bucket.url, sequences=(EPISODE,)).setup()
    dataset.download()
    [(identity, source)] = dataset.discover()
    dataset.convert(identity, source, force=False)
    return dataset.targets(identity)


def local_raw(raw: Path, data: bytes) -> Path:
    """A raw root holding one episode and its manifest row, as download leaves it; for converts that need no bucket."""
    (raw / "episodes").mkdir(parents=True)
    (raw / f"episodes/{EPISODE}.rrd").write_bytes(data)
    rows: dict[str, list[object]] = {
        "episode_id": [EPISODE], "rrd_key": [f"RoboCap-10k/episodes/{EPISODE}.rrd"], "rrd_bytes": [len(data)],
        "rrd_sha256": [hashlib.sha256(data).hexdigest()], "duration_s": [0.1], "task": ["Picks up a cup."], "hf_shard": ["shard-0000"], "hf_episode_index": [7],
    }  # fmt: skip
    pq.write_table(pa.table(rows), raw / "manifest.parquet")
    return raw


def test_download_fetches_the_manifest_and_only_the_named_episode_verified_and_world_readable(bucket: PublicBucket, tmp_path: Path) -> None:
    GsiRobocapConfig(root=tmp_path / "raw", url=bucket.url, sequences=(EPISODE,)).setup().download()
    served: list[str] = list(bucket.served)  # this server ignores Range: the episode's ranged GET gets a 200, then one plain GET
    (tmp_path / "episodes.txt").write_text(f"{EPISODE}\n")
    GsiRobocapConfig(root=tmp_path / "raw", url=bucket.url, episodes_file=tmp_path / "episodes.txt").setup().download()  # the same episode, by file

    assert bucket.served == served, "a verified file is not fetched again"
    assert set(served) == {"RoboCap-10k/manifest.parquet", f"RoboCap-10k/episodes/{EPISODE}.rrd"}
    episode: Path = tmp_path / f"raw/episodes/{EPISODE}.rrd"
    assert episode.read_bytes() == (bucket.root / f"RoboCap-10k/episodes/{EPISODE}.rrd").read_bytes()
    assert {episode.stat().st_mode & 0o777, (tmp_path / "raw/manifest.parquet").stat().st_mode & 0o777} == {0o644}


def test_download_needs_named_episodes_and_refuses_unknown_ones(bucket: PublicBucket, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--sequences"):
        GsiRobocapConfig(root=tmp_path, url=bucket.url).setup().download()
    with pytest.raises(ValueError, match="ep_missing"):
        GsiRobocapConfig(root=tmp_path, url=bucket.url, sequences=("ep_missing",)).setup().download()


def test_bytes_that_differ_from_the_manifest_never_take_the_name(bucket: PublicBucket, tmp_path: Path) -> None:
    (bucket.root / f"RoboCap-10k/episodes/{EPISODE}.rrd").write_bytes(episode_rrd(caption_drift=True))  # other bytes than the manifest's sha256
    with pytest.raises(transports.IntegrityError):
        GsiRobocapConfig(root=tmp_path, url=bucket.url, sequences=(EPISODE,)).setup().download()
    assert not (tmp_path / f"episodes/{EPISODE}.rrd").exists()


def test_convert_writes_the_cpu_layers_leaves_hand_mesh_to_the_gpu_step_and_keeps_the_raw_episode(
    bucket: PublicBucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    targets: dict[str, Path] = converted(bucket, tmp_path / "raw", tmp_path / "out", monkeypatch)

    written: set[str] = {layer for layer, target in targets.items() if target.is_file()}
    assert written == {"base", "pose", "projections", "actions"}
    assert targets["hand_mesh"].parent.name == "hand_mesh" and not targets["hand_mesh"].exists()
    assert (tmp_path / f"raw/episodes/{EPISODE}.rrd").is_file(), "the raw episode stays as shipped"


def test_the_whole_path_and_the_trail_follow_the_pose_track_a_point_per_camera_frame(
    bucket: PublicBucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base: rrc.ChunkStore = read_back(converted(bucket, tmp_path / "raw", tmp_path / "out", monkeypatch)["base"])

    strip: object = static_values(base, schema.trajectory_path("slam"))["strips"]  # the first (only) strip
    assert np.allclose(np.asarray(strip), [world_T_rig(frame)[:3, 3] for frame in range(FRAMES)], atol=1e-6), "GSI's own /slam/path is not copied"
    trail = base.reader(index=schema.TIMELINE, contents=schema.trail_path("slam")).to_arrow_table()
    assert trail.filter(trail.column(schema.TIMELINE).is_valid()).num_rows == FRAMES, "GSI's SLAM is per frame: a trail row per pose"


def test_captions_become_two_state_lanes_and_the_extras_typed_properties(
    bucket: PublicBucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    targets: dict[str, Path] = converted(bucket, tmp_path / "raw", tmp_path / "out", monkeypatch)
    actions: rrc.ChunkStore = read_back(targets["actions"])
    lanes: dict[str, list[object]] = {}
    for level in ("high_level", "low_level"):
        table = actions.reader(index=schema.FRAME_INDEX, contents=schema.actions_path(level)).to_arrow_table().sort_by(schema.FRAME_INDEX)
        lanes[level] = list(
            zip(
                table.column(schema.FRAME_INDEX).to_pylist(), table.column(f"{schema.actions_path(level)}:StateChange:state").to_pylist(), strict=True
            )
        )
    assert lanes["high_level"] == [(0, ["Picks up a cup."]), (FRAMES, [""])], "one lane per task across its units"
    assert lanes["low_level"] == [(0, ["Reaches for the cup."]), (2, ["Lifts it."]), (FRAMES, [""])]
    assert recording_properties(actions, "actions")["unit_task_ids"] == ["task_1", "task_1"]

    base: rrc.ChunkStore = read_back(targets["base"])
    captions: dict[str, object] = recording_properties(base, "captions")
    assert (captions["scene"], captions["n_units"], captions["task_ids"], captions["caption_mode"]) == ("A kitchen.", 2, ["task_1"], "full")
    assert "json" not in captions, "the blob is dropped once its units equal /captions"
    assert recording_properties(base, "dense_captions") == {}, "GSI's own group keeps its name: ours must not clash with it"
    provenance: dict[str, object] = recording_properties(base, "gsi_provenance")
    assert (provenance["release"], provenance["hf_shard"], provenance["source_files"]) == ("oss-10k/v1", "shard-0000", ["hand/left_eye.mp4"])
    assert recording_properties(base, "gsi_slam")["frames_without_pose"] == 0
    assert recording_properties(base, "capture")["gop"] == 33
    assert recording_properties(read_back(targets["pose"]), "pose")["mano_transl_encoding"].startswith("metres: the wrist joint")  # type: ignore[union-attr]


def test_a_caption_track_that_differs_from_the_dense_units_is_refused(bucket: PublicBucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data: bytes = episode_rrd(caption_drift=True)
    (bucket.root / f"RoboCap-10k/episodes/{EPISODE}.rrd").write_bytes(data)
    table: pa.Table = pq.read_table(bucket.root / "RoboCap-10k/manifest.parquet")
    table = table.set_column(table.schema.get_field_index("rrd_bytes"), "rrd_bytes", pa.array([len(data), 1]))
    table = table.set_column(table.schema.get_field_index("rrd_sha256"), "rrd_sha256", pa.array([hashlib.sha256(data).hexdigest(), "0" * 64]))
    pq.write_table(table, bucket.root / "RoboCap-10k/manifest.parquet")
    with pytest.raises(ValueError, match="/captions differs"):
        converted(bucket, tmp_path / "raw", tmp_path / "out", monkeypatch)


def test_a_mano_cell_of_the_wrong_width_is_refused_and_an_empty_one_is_a_missing_hand(tmp_path: Path) -> None:
    from dataforge.datasets.gsi_robocap_hands import fixed

    table: pa.Table = pa.table({schema.FRAME_INDEX: [0, 1, 2], "betas": [[0.5] * 10, [], None]})
    rows: Float64[ndarray, "t w"] = fixed(table, "betas", 10, tmp_path / "pose.rrd")
    assert rows[0].tolist() == [0.5] * 10 and np.isnan(rows[1:]).all(), "a null or empty row is a missing hand"
    damaged: pa.Table = pa.table({schema.FRAME_INDEX: [0, 7], "betas": [[0.5] * 10, [0.5] * 9]})
    with pytest.raises(ValueError, match="betas holds 9 values on frame 7, not 10"):
        fixed(damaged, "betas", 10, tmp_path / "pose.rrd")


def test_a_manifest_row_that_does_not_name_an_rrd_is_refused_naming_the_episode(tmp_path: Path) -> None:
    from dataforge.datasets.gsi_robocap_source import MANIFEST_COLUMNS, manifest_rows

    good: dict[str, object] = {
        "episode_id": "ep_a", "rrd_key": "RoboCap-10k/episodes/ep_a.rrd", "rrd_bytes": 3, "rrd_sha256": "0" * 64,
        "duration_s": 1.0, "task": "t", "hf_shard": "shard-0000", "hf_episode_index": 0,
    }  # fmt: skip
    manifest: Path = tmp_path / "manifest.parquet"
    for name, bad in (("ep_null", {"rrd_bytes": None}), ("ep_hash", {"rrd_sha256": "not-a-digest"})):
        rows: list[dict[str, object]] = [good, {**good, "episode_id": name, **bad}]
        pq.write_table(pa.table({column: [row[column] for row in rows] for column in MANIFEST_COLUMNS}), manifest)
        assert [row.episode_id for row in manifest_rows(manifest, ["ep_a"])] == ["ep_a"], "only the selected rows are decoded"
        with pytest.raises(ValueError, match=f"the row of {name} does not decode"):
            manifest_rows(manifest, None)
    for name in ("../ep_b", "/tmp/ep_b", "ep_*", "ep_b/x", ".ep_b", ""):  # the id names files and a cleanup glob: one literal name only
        pq.write_table(pa.table({column: [row[column] for row in (good, {**good, "episode_id": name})] for column in MANIFEST_COLUMNS}), manifest)
        with pytest.raises(ValueError, match="is not a GSI episode id"):
            manifest_rows(manifest, None)


def test_convert_in_worker_processes_writes_the_layers_and_one_timing_record_per_episode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``--processes`` converts in spawned workers (the GIL caps threaded jobs); the parent keeps the timing file."""
    from dataforge.apis import convert
    from dataforge.timing import ConvertRecord, load_records

    raw: Path = local_raw(tmp_path / "raw", episode_rrd())
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))
    dataset = GsiRobocapConfig(root=raw, sequences=(EPISODE,)).setup()
    [(identity, _)] = dataset.discover()
    convert.main(convert.Config(dataset=GsiRobocapConfig(root=raw, sequences=(EPISODE,)), processes=2))
    targets: dict[str, Path] = dataset.targets(identity)
    assert all(targets[layer].is_file() for layer in ("base", "pose", "projections", "actions"))
    assert (raw / f"episodes/{EPISODE}.rrd").is_file(), "the converted episode stays: it is the gsi layer (source_layer)"
    [record] = load_records(tmp_path / "out/timing/convert.jsonl", ConvertRecord)
    assert record.error is None and record.recording_id == f"gsi-robocap__{EPISODE}" and record.stage_s["write:base"] > 0


def test_discover_reads_the_manifest_once_and_convert_never_reopens_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each discovered episode carries its manifest row, so convert (a worker process, with ``--processes``) needs no manifest."""
    raw: Path = local_raw(tmp_path / "raw", episode_rrd())
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))
    dataset = GsiRobocapConfig(root=raw, sequences=(EPISODE,)).setup()
    [(identity, source)] = dataset.discover()
    (raw / "manifest.parquet").unlink()
    dataset.convert(identity, source, force=False)
    assert recording_properties(read_back(dataset.targets(identity)["base"]), "capture")["category"] == "Picks up a cup."
    (raw / f"episodes/{EPISODE}.rrd").rename(raw / "episodes/ep_unlisted.rrd")
    local_raw(tmp_path / "listed", episode_rrd()).joinpath("manifest.parquet").rename(raw / "manifest.parquet")
    with pytest.raises(ValueError, match=r"no row for the downloaded episode\(s\) \['ep_unlisted'\]"):
        GsiRobocapConfig(root=raw).setup().discover()


def test_the_base_points_at_gsis_videos_on_gsis_clocks_and_links_the_projections_to_its_image_frames(
    bucket: PublicBucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No video sample is copied: each camera's video is a pointer to GSI's stream, a timestamp per frame from the first
    sample, naming GSI's clocks for ours; the projections sit in GSI's image frame (``tf#``, the same lens)."""
    targets: dict[str, Path] = converted(bucket, tmp_path / "raw", tmp_path / "out", monkeypatch)
    base: rrc.ChunkStore = read_back(targets["base"])
    assert not any(name.endswith("VideoStream:sample") for chunk in rrc.RrdReader(targets["base"]).stream().to_chunks() for name in chunk.to_record_batch().schema.names)
    for cam, view in enumerate(VIEWS):
        statics: dict[str, object] = static_values(base, schema.video_path(0, cam))
        assert (statics["video_reference"], statics["video_time_clock"], statics["frame_index_clock"]) == (f"/camera/{view}/image", "capture_time", "frame")
        table: pa.Table = base.reader(index="frame", contents=schema.video_path(0, cam)).to_arrow_table().sort_by("frame")
        assert table.column("frame").to_pylist() == list(range(FRAMES))
        assert [cell[0] for cell in table.column(f"{schema.video_path(0, cam)}:VideoFrameReference:timestamp").to_pylist()] == [frame * FRAME_NS for frame in range(FRAMES)]
        assert static_values(base, schema.coco133_uv_projected_path(0, cam))["frame"] == f"tf#/camera/{view}/image"


def test_every_layer_carries_gsis_capture_time_and_frame_beside_our_clocks(bucket: PublicBucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    targets: dict[str, Path] = converted(bucket, tmp_path / "raw", tmp_path / "out", monkeypatch)
    for layer in ("base", "pose", "projections", "actions"):
        for chunk in rrc.RrdReader(targets[layer]).stream().to_chunks():
            batch: pa.RecordBatch = chunk.to_record_batch()
            if schema.TIMELINE not in batch.schema.names:
                continue
            video_time: list[int] = batch.column(schema.TIMELINE).cast(pa.int64()).to_pylist()
            assert batch.column("capture_time").cast(pa.int64()).to_pylist() == [T0_NS + ns for ns in video_time], f"{layer} {chunk.entity_path}"
            if schema.FRAME_INDEX in batch.schema.names:
                assert batch.column("frame").to_pylist() == batch.column(schema.FRAME_INDEX).to_pylist(), f"{layer} {chunk.entity_path}"


def test_the_gsi_layer_is_the_downloaded_episode_else_its_object_in_the_bucket(tmp_path: Path) -> None:
    dataset = GsiRobocapConfig(root=local_raw(tmp_path / "raw", episode_rrd()), url="https://bucket.example").setup()
    assert dataset.source_layer == "gsi"
    assert dataset.source_uri(f"gsi-robocap__{EPISODE}") == (tmp_path / f"raw/episodes/{EPISODE}.rrd").resolve().as_uri()
    assert dataset.source_uri("gsi-robocap__ep_elsewhere") == "https://bucket.example/RoboCap-10k/episodes/ep_elsewhere.rrd"


# ── The shared GSI reader and writers (dataforge.gsi): frames, world hands, projections, a SLAM dropout ──


def rows(store: rrc.ChunkStore, entity: str, component: str) -> list:
    """One component of an entity, one value per ``frame_index`` row in order."""
    table = store.reader(index=schema.FRAME_INDEX, contents=entity).to_arrow_table().sort_by(schema.FRAME_INDEX)
    return table.column(next(name for name in table.column_names if name.endswith(component))).to_pylist()


def rig_T_cam(store: rrc.ChunkStore, cam: int) -> Float64[ndarray, "4 4"]:
    """A camera's static ``rig_T_cam`` as written."""
    values: dict[str, object] = static_values(store, schema.cam_path(0, cam))
    pose: Float64[ndarray, "4 4"] = np.eye(4)
    pose[:3, :3] = np.asarray(values["mat3x3"], dtype=np.float64).reshape(3, 3).T
    pose[:3, 3] = np.asarray(values["translation"], dtype=np.float64).reshape(3)
    return pose


def written_world_T_rig(store: rrc.ChunkStore, frame: int) -> Float64[ndarray, "4 4"]:
    """The rig node's temporal pose on one frame, as written."""
    pose: Float64[ndarray, "4 4"] = np.eye(4)
    pose[:3, :3] = np.asarray(rows(store, schema.rig_path(0), "Transform3D:mat3x3")[frame], dtype=np.float64).reshape(3, 3).T
    pose[:3, 3] = np.asarray(rows(store, schema.rig_path(0), "Transform3D:translation")[frame], dtype=np.float64).reshape(3)
    return pose


def flu_rdf() -> Float64[ndarray, "4 4"]:
    """The fixed turn from an RDF camera frame to GSI's FLU one, as a pose."""
    from dataforge.gsi.source import FLU_R_RDF

    turn: Float64[ndarray, "4 4"] = np.eye(4)
    turn[:3, :3] = FLU_R_RDF
    return turn


def test_every_camera_keeps_gsis_world_pose_in_an_rdf_frame(bucket: PublicBucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base: rrc.ChunkStore = read_back(converted(bucket, tmp_path / "raw", tmp_path / "out", monkeypatch)["base"])

    np.testing.assert_allclose(rig_T_cam(base, 0), np.eye(4), atol=1e-6, err_msg="cam_00, left_front, is the rig frame")
    for cam in range(len(VIEWS)):
        pinhole: dict[str, object] = static_values(base, schema.pinhole_path(0, cam))
        assert pinhole["camera_xyz"] == [3, 2, 5], "RDF"
        np.testing.assert_allclose(np.asarray(pinhole["image_from_camera"]).reshape(3, 3).T, view_intrinsics(cam), err_msg="K as shipped")
        for frame in range(FRAMES):
            expected: Float64[ndarray, "4 4"] = world_T_rig(frame) @ view_pose(cam) @ flu_rdf()
            np.testing.assert_allclose(written_world_T_rig(base, frame) @ rig_T_cam(base, cam), expected, atol=1e-5)


def test_the_hands_reach_the_world_and_every_view_through_its_pinhole(bucket: PublicBucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    targets: dict[str, Path] = converted(bucket, tmp_path / "raw", tmp_path / "out", monkeypatch)
    pose: rrc.ChunkStore = read_back(targets["pose"])
    projections: rrc.ChunkStore = read_back(targets["projections"])

    for frame in range(FRAMES):
        coco: Float32[ndarray, "133 3"] = np.asarray(rows(pose, schema.coco133_xyz_path(), ":positions")[frame], dtype=np.float32)
        for side, slots in ((0, slice(91, 112)), (1, slice(112, 133))):
            expected: Float64[ndarray, "21 3"] = rig_keypoints(frame, side) @ world_T_rig(frame)[:3, :3].T + world_T_rig(frame)[:3, 3]
            np.testing.assert_allclose(coco[slots], expected, atol=1e-5)
        assert np.isnan(coco[:91]).all()
    assert rows(pose, f"{schema.hands_path('left')}/confidence", "Scalars:scalars") == [[1.0], [0.0], [1.0]], "GSI's is_usable"
    off_image: int = 0
    for cam in range(len(VIEWS)):
        pixels: Float32[ndarray, "133 2"] = np.asarray(rows(projections, schema.coco133_uv_projected_path(0, cam), ":positions")[0], dtype=np.float32)
        in_cam: Float64[ndarray, "21 3"] = (rig_keypoints(0, 0) - view_pose(cam)[:3, 3]) @ view_pose(cam)[:3, :3]
        optical: Float64[ndarray, "21 3"] = np.stack([-in_cam[:, 1], -in_cam[:, 2], in_cam[:, 0]], axis=1)
        expected_px: Float64[ndarray, "21 2"] = (optical @ view_intrinsics(cam).T)[:, :2] / optical[:, 2:]
        inside = (optical[:, 2] > 0) & (expected_px[:, 0] >= 0) & (expected_px[:, 0] < 1920) & (expected_px[:, 1] >= 0) & (expected_px[:, 1] < 1080)
        np.testing.assert_allclose(pixels[91:112][inside], expected_px[inside], atol=1e-2)
        assert np.isnan(pixels[91:112][~inside]).all()
        off_image += int((~inside).sum())
    assert 0 < off_image < 21 * len(VIEWS), "the views see joints both on and off the image"


def test_every_joint_of_a_hand_carries_its_is_usable_flag_as_its_confidence(bucket: PublicBucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    targets: dict[str, Path] = converted(bucket, tmp_path / "raw", tmp_path / "out", monkeypatch)
    pose: Float32[ndarray, "f 133"] = np.asarray(rows(read_back(targets["pose"]), schema.coco133_xyz_path(), ":confidences"), dtype=np.float32)
    pixels: Float32[ndarray, "f 133"] = np.asarray(rows(read_back(targets["projections"]), schema.coco133_uv_projected_path(0, 0), ":confidences"), dtype=np.float32)

    for confidence in (pose, pixels):
        assert set(np.unique(confidence[:, 91:133])) == {0.0, 1.0}, "both values, nothing invented"
        np.testing.assert_array_equal(confidence[1, 91:112], 0.0, err_msg="the left hand is not usable on frame 1")
        np.testing.assert_array_equal(confidence[[0, 2], 91:112], 1.0)
        np.testing.assert_array_equal(confidence[:, 112:133], 1.0, err_msg="the right hand is usable on every frame")
        np.testing.assert_array_equal(confidence[:, :91], 0.0, err_msg="GSI has no body or face joints")
    assert np.isfinite(pose).all() and np.isfinite(pixels).all()


def test_a_slam_dropout_hides_the_rig_and_the_world_hands_for_that_frame(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw: Path = local_raw(tmp_path / "raw", episode_rrd(dropout_frame=1))
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))
    dataset = GsiRobocapConfig(root=raw, sequences=(EPISODE,)).setup()
    [(identity, source)] = dataset.discover()
    dataset.convert(identity, source, force=False)
    targets: dict[str, Path] = dataset.targets(identity)
    base: rrc.ChunkStore = read_back(targets["base"])
    pose: rrc.ChunkStore = read_back(targets["pose"])

    assert np.isnan(written_world_T_rig(base, 1)[:3]).all(), "exoego:v2: a NaN world_T_rig on the dropout frame"
    np.testing.assert_allclose(written_world_T_rig(base, 2) @ rig_T_cam(base, 3), world_T_rig(2) @ view_pose(3) @ flu_rdf(), atol=1e-5)
    assert recording_properties(base, "capture")["slam_missing_frames"] == 1
    assert base.reader(index=schema.TIMELINE, contents=schema.trail_path("slam")).to_arrow_table().num_rows == FRAMES - 1
    assert np.isnan(np.asarray(rows(pose, schema.coco133_xyz_path(), ":positions")[1], dtype=np.float32)).all(), "no world position without a pose"
    pixels = np.asarray(rows(read_back(targets["projections"]), schema.coco133_uv_projected_path(0, 0), ":positions")[1], dtype=np.float32)
    assert np.isfinite(pixels[91:133]).all(), "projections need no SLAM: the hands are in GSI's rig frame"


def test_an_episode_without_a_footer_converts_to_the_same_layers_through_full_streams(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """GSI's rrds have a footer, so convert loads only the chunks each read keeps; a legacy rrd without one takes the full-stream
    fallback (``episode_streams``) and gives the same layers."""
    from dataforge.apis.compare_layers import compare_layers

    footered: Path = tmp_path / "footered.rrd"
    footered.write_bytes(episode_rrd())
    legacy: Path = tmp_path / "legacy.rrd"
    with rr.RecordingStream("gsi-oss-six-view", recording_id=EPISODE, send_properties=False) as recording:
        recording.save(legacy, write_footer=False)
        recording.send_chunks(rrc.RrdReader(footered).stream())
    with pytest.raises(RuntimeError, match="no footer/manifest"):
        rrc.RrdReader(legacy).store()
    targets: dict[str, dict[str, Path]] = {}
    for name, rrd in (("footered", footered), ("legacy", legacy)):
        monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / name / "out"))
        dataset = GsiRobocapConfig(root=local_raw(tmp_path / name / "raw", rrd.read_bytes()), sequences=(EPISODE,)).setup()
        [(identity, source)] = dataset.discover()
        dataset.convert(identity, source, force=False)
        targets[name] = dataset.targets(identity)
    for layer in ("base", "pose", "projections", "actions"):
        run_fields: list[tuple[str, str]] = [(f"/__properties/run_{layer}", field) for field in ("started_at", "wall_s", "process_peak_rss_mb", "environment", "config")]
        other_bytes: list[tuple[str, str]] = [("/__properties/capture", "rrd_sha256")]  # the two files' own hashes
        assert compare_layers(targets["footered"][layer], targets["legacy"][layer], ignore=run_fields + other_bytes).mismatches == [], layer


@pytest.mark.parametrize("frames", [[0, 1, 2], [0, None, 2]])
def test_the_retimer_keeps_every_framed_row_and_moves_it_onto_the_exoego_clocks(tmp_path: Path, frames: list[int | None]) -> None:
    """Every framed row survives with its value, on video_time and frame_index; a row without a frame goes."""
    from dataforge.gsi.source import Retimer

    rec: rr.RecordingStream = rr.RecordingStream("retimer", recording_id="retimer", send_properties=False)
    rec.save(tmp_path / "in.rrd")
    for row, frame in enumerate(frames):
        rec.set_time(schema.CAPTURE_TIMELINE, duration=np.timedelta64(5_000_000_000 + row, "ns"))
        if frame is None:
            rec.disable_timeline("frame")
        else:
            rec.set_time("frame", sequence=frame)
        rec.log("/camera/left_front", rr.Scalars(float(row)))
    rec.flush()
    del rec
    moved: list[pa.RecordBatch] = [
        out.to_record_batch() for chunk in rrc.RrdReader(tmp_path / "in.rrd").stream().to_chunks() if not chunk.is_static
        for out in Retimer(5_000_000_000)(chunk)
    ]  # fmt: skip
    table: pa.Table = pa.Table.from_batches(moved).sort_by(schema.FRAME_INDEX)
    kept: list[int] = [row for row, frame in enumerate(frames) if frame is not None]
    assert table.column(schema.FRAME_INDEX).to_pylist() == [frames[row] for row in kept]
    assert [value.value for value in table.column(schema.TIMELINE).to_pylist()] == kept, "video_time counts from the first frame"
    assert [values[0] for values in table.column("Scalars:scalars").to_pylist()] == [float(row) for row in kept]
    assert not {"frame", "source_frame"} & set(table.column_names)


def test_the_table_card_draws_the_soma_x_meshes_and_joints_and_not_the_133_point_keypoints(tmp_path: Path) -> None:
    card: rrb.Blueprint = GsiRobocapConfig(root=tmp_path).setup().table_blueprint()
    scene, pane = writing.blueprint_views(card)
    hidden: set[str] = {schema.coco133_xyz_path(), schema.coco133_uv_projected_path(0, 0)}
    hands: set[str] = {path for side in ("left", "right") for path in (schema.hand_mesh_path(side), soma_x.joints_path(side))}
    assert all(f"- {path}" in scene.contents for path in hidden)  # type: ignore[operator]
    assert not any(f"- {path}" in scene.contents for path in hands), "the XLO meshes are small: the card draws them, as the full view does"  # type: ignore[operator]
    assert not hidden & set(pane.contents)  # type: ignore[arg-type]
    assert hands <= set(pane.contents), "the pane projects each hand's mesh and joints"  # type: ignore[arg-type]
