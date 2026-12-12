"""FORM-HOI's ``soma`` and ``mhr`` layers: parameter records, frame convention, layer contents, alignment metrics."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import rerun as rr
import torch
from conftest import FORM_HOI_PROBE, MemoryNpz, column_rows, read_back, recording_properties, register_synthetic_numpy
from test_form_hoi_source import make_episode, mhr_params

if TYPE_CHECKING:
    from rerun.chunk import ChunkStore

    from dataforge.datasets.form_hoi_body import BodyModel, BodyTrack



def soma_npz(path: Path, frames: int, **overrides: object) -> Path:
    """A ``soma_params.npz`` in the release layout, with ``overrides`` replacing fields."""
    values: dict[str, object] = {
        "poses": np.zeros((frames, 77, 3), dtype=np.float32),
        "transl": np.zeros((frames, 3), dtype=np.float32),
        "joint_names": np.array([f"J{index}" for index in range(77)]),
        "identity_model_type": np.array("mhr"),
        "identity_coeffs": np.ones((frames, 45), dtype=np.float32),
        "keep_root": np.array(False),
        "absolute_pose": np.array(False),
        "rotation_repr": np.array("rotvec"),
        "unit": np.array("meters"),
        "scale_params": np.ones((frames, 68), dtype=np.float32),
        "joint_orient": np.zeros((78, 3, 3), dtype=np.float32),
    } | overrides
    return register_synthetic_numpy(path, MemoryNpz(values))


def mhr_pt(path: Path, frames: int, *, keypoint_frames: int | None = None) -> Path:
    """A ``mhr_params_mv.pt`` in the release layout."""
    shapes: dict[str, tuple[int, ...]] = {
        "global_rot": (frames, 3),
        "body_pose_params": (frames, 133),
        "hand_pose_params": (frames, 108),
        "scale_params": (frames, 28),
        "shape_params": (frames, 45),
        "pred_cam_t": (frames, 3),
        "pred_keypoints_3d": (keypoint_frames or frames, 70, 3),
        "pred_joint_coords": (frames, 127, 3),
        "mhr_model_params": (frames, 204),
    }
    torch.save({name: torch.zeros(shape) for name, shape in shapes.items()}, path)
    return path


def test_world_from_model_flips_y_and_z() -> None:
    """Catches a wrong axis convention: the bodies would stand upside down behind camera 0."""
    from dataforge.datasets.form_hoi_body import world_from_model

    model: np.ndarray = np.array([[0.1, 0.2, 3.0]], dtype=np.float32)
    assert world_from_model(model)[0].tolist() == pytest.approx([0.1, -0.2, -3.0])
    assert world_from_model(model).dtype == np.float32


def mhr_mesh_pt(path: Path, frames: int, *, faces: int = 36874) -> Path:
    """A ``mhr_mesh_mv.pt`` in the release layout (vertices x = frame index)."""
    vertices: torch.Tensor = torch.zeros(frames, 18439, 3)
    vertices[..., 0] = torch.arange(frames, dtype=torch.float32)[:, None]
    torch.save({"pred_vertices": vertices, "faces": torch.zeros(faces, 3, dtype=torch.int64)}, path)
    return path


def test_mhr_layer_is_the_shipped_mesh_with_the_shipped_keypoints(tmp_path: Path) -> None:
    """Catches the shipped mesh read with the wrong dtype, frames out of order, or the keypoints and the mesh of
    different frame counts paired (the layer would then hold one model's frames against another's)."""
    from dataforge.datasets.form_hoi_body import mhr_track, read_mhr_mesh, read_mhr_params

    track = mhr_track(read_mhr_params(mhr_pt(tmp_path / "mhr_params_mv.pt", 3)), read_mhr_mesh(mhr_mesh_pt(tmp_path / "mhr_mesh_mv.pt", 3)))
    assert track.vertices.dtype == np.float32 and track.faces.dtype == np.uint32
    assert track.vertices[:, 0, 0].tolist() == [0.0, 1.0, 2.0]
    assert (track.lod, len(track.joint_names), track.joints.shape) == ("lod1", 70, (3, 70, 3))
    with pytest.raises(ValueError, match="frames"):
        mhr_track(read_mhr_params(tmp_path / "mhr_params_mv.pt"), read_mhr_mesh(mhr_mesh_pt(tmp_path / "short.pt", 2)))
    with pytest.raises(ValueError, match="36874"):
        read_mhr_mesh(mhr_mesh_pt(tmp_path / "other_lod.pt", 3, faces=1186))


def test_soma_params_take_the_one_identity_and_keep_the_pose_rows(tmp_path: Path) -> None:
    """Catches identity rows kept per frame (or averaged) and a dtype drift from the release's float32."""
    from dataforge.datasets.form_hoi_body import read_soma_params

    params = read_soma_params(soma_npz(tmp_path / "soma_params.npz", 4))
    assert params.identity_coeffs.shape == (45,) and params.scale_params.shape == (68,)
    assert params.poses.shape == (4, 77, 3) and params.poses.dtype == np.float32
    assert params.joint_names[:2] == ("J0", "J1")


def test_soma_params_refuse_a_varying_identity(tmp_path: Path) -> None:
    """Catches a release whose identity changes per frame being silently posed with frame 0's body."""
    from dataforge.datasets.form_hoi_body import read_soma_params

    varying: np.ndarray = np.ones((3, 45), dtype=np.float32)
    varying[2, 0] = 2.0
    with pytest.raises(ValueError, match="identity_coeffs varies"):
        read_soma_params(soma_npz(tmp_path / "soma_params.npz", 3, identity_coeffs=varying))


@pytest.mark.parametrize(("field", "value"), [("absolute_pose", np.array(True)), ("unit", np.array("centimeters")), ("rotation_repr", np.array("quat"))])
def test_soma_params_refuse_another_layout(tmp_path: Path, field: str, value: np.ndarray) -> None:
    """Catches a parameter layout the forward does not implement (absolute rotations, cm, quaternions) passing unnoticed."""
    from dataforge.datasets.form_hoi_body import read_soma_params

    with pytest.raises(ValueError, match="layout"):
        read_soma_params(soma_npz(tmp_path / "soma_params.npz", 2, **{field: value}))


def test_mhr_params_map_the_release_fields(tmp_path: Path) -> None:
    """Catches a wrong field mapping (e.g. keypoints read from pred_joint_coords, 127 joints) and identity kept per frame."""
    from dataforge.datasets.form_hoi_body import read_mhr_params

    params = read_mhr_params(mhr_pt(tmp_path / "mhr_params_mv.pt", 5))
    assert params.keypoints.shape == (5, 70, 3) and params.model_params.shape == (5, 204) and params.shape_params.shape == (45,)


def test_mhr_params_refuse_a_row_count_mismatch(tmp_path: Path) -> None:
    """Catches an off-by-one frame count between the release's per-frame arrays."""
    from dataforge.datasets.form_hoi_body import read_mhr_params

    with pytest.raises(ValueError, match="frame count"):
        read_mhr_params(mhr_pt(tmp_path / "mhr_params_mv.pt", 5, keypoint_frames=4))


def tetra_track(frames: int, model: BodyModel = "soma") -> BodyTrack:
    """A tetrahedron body moving along x, two joints."""
    from dataforge.datasets.form_hoi_body import BodyTrack

    base: np.ndarray = np.array([[0, 0, 3], [0.1, 0, 3], [0, 0.1, 3], [0, 0, 3.1]], dtype=np.float32)
    vertices: np.ndarray = np.stack([base + np.array([0.01 * i, 0, 0], dtype=np.float32) for i in range(frames)])
    return BodyTrack(
        model=model,
        lod="xlo",
        faces=np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.uint32),
        vertices=vertices,
        joints=vertices[:, :2].copy(),
        joint_names=("a", "b"),
        links=((0, 1),),
        static_params={"identity_coeffs": np.ones(45, dtype=np.float32), "scale_params": np.ones(68, dtype=np.float32)}
        if model == "soma"
        else {"shape_params": np.ones(45, dtype=np.float32)},
        temporal_params={"poses": np.zeros((frames, 231), dtype=np.float32), "transl": np.zeros((frames, 3), dtype=np.float32)}
        if model == "soma"
        else {"model_params": np.zeros((frames, 204), dtype=np.float32)},
        encoding="test",
    )


def test_layer_draws_the_body_on_every_frame(tmp_path: Path) -> None:
    """Catches the body hidden by the object's ``pose_valid`` mask (an object-tracker failure is not a missing body:
    the release ships a valid body row on those frames), and frames dropped or shifted by one."""
    from dataforge import schema
    from dataforge.datasets.form_hoi_body import log_body_geometry

    frames: int = 5
    target: Path = tmp_path / "soma.rrd"
    with rr.RecordingStream("test", recording_id="r") as recording:
        recording.save(target)
        log_body_geometry(recording, tetra_track(frames), times_ns=np.arange(frames, dtype=np.int64) * 33_333_333, frame_indices=np.arange(frames, dtype=np.int64))
    store = read_back(target)
    positions = column_rows(store, f"{schema.body_path('soma')}/mesh:Mesh3D:vertex_positions")
    drawn: dict[int, list[list[float]]] = {
        row[schema.TIMELINE].value: row[f"{schema.body_path('soma')}/mesh:Mesh3D:vertex_positions"] for row in positions.to_pylist()
    }
    times: list[int] = [0, 33_333_333, 66_666_666, 99_999_999, 133_333_332]
    assert [time for time, vertices in drawn.items() if vertices] == times
    assert [drawn[time][0][0] for time in times] == pytest.approx([0.0, 0.01, 0.02, 0.03, 0.04])
    table = store.reader(index=schema.TIMELINE).to_arrow_table()
    clear: str = f"{schema.body_path('soma')}/mesh:Clear:is_recursive"
    assert clear not in table.column_names or table.column(clear).null_count == len(table)  # no frame cleared
    joints = column_rows(store, f"{schema.body_path('soma')}/joints:Points3D:positions")
    assert [len(row) for row in joints.column(f"{schema.body_path('soma')}/joints:Points3D:positions").to_pylist()] == [2] * frames


def write_default_body_layer(tmp_path: Path, model: BodyModel) -> Path:
    """A 3-frame body layer as the dataset writes it: ``soma`` a tetrahedron track, ``mhr`` zero parameters."""
    from dataforge.datasets.form_hoi_body import write_mhr_layer, write_soma_layer

    target: Path = tmp_path / f"{model}.rrd"
    times_ns: np.ndarray = np.arange(3, dtype=np.int64)
    with rr.RecordingStream("test", recording_id="r") as recording:
        recording.save(target)
        if model == "soma":
            write_soma_layer(recording, tetra_track(3), times_ns=times_ns, frame_indices=times_ns)
        else:
            write_mhr_layer(recording, mhr_params(3), times_ns=times_ns, frame_indices=times_ns)
    return target


def static_params(store: ChunkStore, model: BodyModel) -> dict[str, object]:
    """The static values of a body layer's params entity, by field name."""
    from dataforge import schema

    table = store.reader(index=None, contents=f"{schema.body_path(model)}/params").to_arrow_table()
    return {name.rsplit(":", 1)[-1]: values[0] for name, values in table.to_pylist()[0].items() if values is not None and ":" in name}


def test_body_layer_properties_describe_the_layer(tmp_path: Path) -> None:
    """Catches a body layer written without its description (model, level of detail, sizes, ``alignment_measured``): the
    catalog table reads it from the layer properties, and the ``mhr`` (convert) and ``soma`` (GPU step) writers share it.
    The parameters-only ``mhr`` layer says ``geometry=False`` instead of a level of detail and sizes."""
    soma = recording_properties(read_back(write_default_body_layer(tmp_path, "soma")), "soma")
    assert soma == {"model": "soma", "lod": "xlo", "num_vertices": 4, "num_faces": 4, "alignment_measured": False}
    mhr = recording_properties(read_back(write_default_body_layer(tmp_path, "mhr")), "mhr")
    assert mhr == {"model": "mhr", "geometry": False, "alignment_measured": False}


def test_default_mhr_layer_holds_the_parameters_and_no_mesh_or_keypoints(tmp_path: Path) -> None:
    """Catches the ``mhr`` layer still writing the release's mesh (240 MB of a 25 s episode) or its keypoints, which
    Pablo dropped on 2026-12-12 for easy viewing and download, or dropping a parameter column; ``soma`` keeps all three."""
    from dataforge import schema

    for model, geometry in (("mhr", False), ("soma", True)):
        store = read_back(write_default_body_layer(tmp_path, model))
        body: str = schema.body_path(model)
        columns: list[str] = store.reader(index=schema.TIMELINE).to_arrow_table().column_names
        assert bool([name for name in columns if name.startswith(f"{body}/mesh")]) is geometry, model
        assert bool([name for name in columns if name.startswith(f"{body}/joints")]) is geometry, model
        expected_param_cols = (f"{body}/params:poses", f"{body}/params:transl") if model == "soma" else (f"{body}/params:model_params",)
        assert all(col in columns for col in expected_param_cols), model


def test_body_layer_provenance_names_each_models_source_and_frame(tmp_path: Path) -> None:
    """Catches N-P2-2: the ``mhr`` layer claimed the SOMA-X repository and a "MHR output / 100" frame for values it takes
    as shipped. Both name the FORM-HOI release they come from; only SOMA names the SOMA-X model that posed it."""
    from dataforge.datasets.form_hoi_source import SOURCE_REPO, SOURCE_REVISION
    from dataforge.soma_x import SOMA_X_REPO_ID, SOMA_X_REVISION

    soma = static_params(read_back(write_default_body_layer(tmp_path, "soma")), "soma")
    mhr = static_params(read_back(write_default_body_layer(tmp_path, "mhr")), "mhr")
    for params in (soma, mhr):
        assert (params["source_repo"], params["source_revision"]) == (SOURCE_REPO, SOURCE_REVISION)
    assert (soma["assets_repo"], soma["assets_revision"]) == (SOMA_X_REPO_ID, SOMA_X_REVISION)
    assert "assets_repo" not in mhr and "lod" not in mhr and "joint_names" not in mhr
    assert str(soma["frame_convention"]).startswith("mesh and joints: world = diag(1,-1,-1) @ SOMA output")
    assert str(mhr["frame_convention"]).startswith("parameters as shipped in mhr_params_mv.pt")


def test_body_step_poses_soma_at_xlo_by_default() -> None:
    """Catches the ``soma`` layer posed at ``low`` (4,505 vertices, 6x the bytes) after Pablo chose ``xlo`` on 2026-12-12."""
    pytest.importorskip("soma", reason="the step imports py-soma-x, only in the dataforge-soma-x environments")
    from dataforge.apis import form_hoi_body, form_hoi_check

    assert form_hoi_body.Config().soma_lod == "xlo" and form_hoi_check.Config().soma_lod == "xlo"


def test_joint_pairs_name_mhr70_keypoints() -> None:
    """Catches a renamed or reordered MHR-70 keypoint breaking the SOMA-MHR joint table."""
    from simplecv.data.skeleton.mhr70 import MHR70_NAMES

    from dataforge.apis.form_hoi_check import JOINT_PAIRS

    assert all(mhr in MHR70_NAMES for _, mhr in JOINT_PAIRS)


@pytest.mark.integration
def test_joint_pairs_name_the_shipped_soma_joints() -> None:
    """Catches a SOMA joint of the joint table that the release does not ship (``soma_params.npz`` names its 77 joints,
    the same names ``soma_track`` checks against SOMA's own skeleton)."""
    if not (FORM_HOI_PROBE / "soma_params.npz").is_file():
        pytest.skip(f"needs the extracted FORM-HOI probe episode at {FORM_HOI_PROBE} (FORM_HOI_PROBE_EPISODE)")
    from dataforge.apis.form_hoi_check import JOINT_PAIRS
    from dataforge.datasets.form_hoi_body import read_soma_params

    names: tuple[str, ...] = read_soma_params(FORM_HOI_PROBE / "soma_params.npz").joint_names
    assert all(soma in names for soma, _ in JOINT_PAIRS)


def test_silhouette_fills_overlapping_triangles() -> None:
    """Catches holes where triangles overlap (one fillPoly over every triangle uses an even-odd fill: 18 % of a body lost)."""
    from dataforge.apis.form_hoi_check import silhouette

    vertices: np.ndarray = np.array([[-0.5, -0.5, 2], [0.5, -0.5, 2], [0, 0.5, 2], [0, -0.5, 2], [0.5, 0.5, 2], [-0.5, 0.5, 2]], dtype=np.float32)
    faces: np.ndarray = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint32)
    intrinsics: np.ndarray = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]])
    filled = silhouette(vertices, faces, intrinsics, np.eye(4), (100, 100))
    assert filled[50, 50] and filled[45, 50]  # inside both triangles


def test_mask_agreement_identical_and_shifted() -> None:
    """Catches IoU or boundary distance measured on the wrong pixels (identical masks must give IoU 1 and 0 px)."""
    from dataforge.apis.form_hoi_check import mask_agreement

    mask: np.ndarray = np.zeros((40, 40), dtype=bool)
    mask[10:30, 10:30] = True
    same = mask_agreement(mask, mask)
    assert same.iou == 1.0 and same.boundary_px == 0.0
    shifted: np.ndarray = np.roll(mask, 2, axis=1)
    moved = mask_agreement(shifted, mask)
    assert moved.iou == pytest.approx(360 / 440) and 0.5 < moved.boundary_px <= 2.0


def test_depth_decode_is_inverse_and_code_zero_is_missing() -> None:
    """Catches depth codes read as millimetres (they are inverse depth) and code 0 decoded as a real distance."""
    from dataforge.datasets.form_hoi_layers import depth_m_from_pixels

    depth = depth_m_from_pixels(np.array([[0, 32768, 13107]], dtype=np.uint16))
    assert np.isnan(depth[0, 0])
    assert depth[0, 1:].tolist() == pytest.approx([65535 / 32768 - 1, 65535 / 13107 - 1])


def test_depth_points_back_project_with_half_res_intrinsics() -> None:
    """Catches a depth pixel back-projected with the colour intrinsics or with x and y swapped."""
    from dataforge.apis.form_hoi_check import depth_points_world

    depth: np.ndarray = np.full((4, 6), 2.0, dtype=np.float32)
    mask: np.ndarray = np.zeros((4, 6), dtype=bool)
    mask[1, 5] = True
    intrinsics: np.ndarray = np.array([[10.0, 0, 3], [0, 20.0, 2], [0, 0, 1]])
    points = depth_points_world(depth, mask, intrinsics, np.eye(4))
    assert points.shape == (1, 3) and points[0].tolist() == pytest.approx([0.4, -0.1, 2.0])


def test_signed_depth_residual_sign() -> None:
    """Catches the residual's sign flipped (depth behind the body must be positive), which would hide a decode bias."""
    from dataforge.apis.form_hoi_check import signed_depth_residual_mm

    vertices: np.ndarray = np.array([[-1, -1, 2], [1, -1, 2], [0, 1, 2]], dtype=np.float32)
    faces: np.ndarray = np.array([[0, 1, 2]], dtype=np.uint32)
    points: np.ndarray = np.array([[0, -0.4, 2.05], [0, -0.4, 1.9]], dtype=np.float32)
    residual = signed_depth_residual_mm(vertices, faces, points, np.zeros(3))
    assert residual[0] > 0 > residual[1]


def test_alignment_report_prints_per_group_joint_offset(capsys: pytest.CaptureFixture[str]) -> None:
    """Catches P1-8: ok and failed groups must print their own mean joint offset, not the whole-episode average."""
    from dataforge.apis.form_hoi_check import Alignment, _print_table
    from dataforge.identity import SequenceIdentity

    alignment = Alignment(
        frames=np.array([0, 1], dtype=np.int64),
        failed=np.array([False, True], dtype=bool),
        joint_mm=np.zeros((2, 22), dtype=np.float64),
        joint_offset_mm=np.array([[0.0, 0.0, 0.0], [200.0, 0.0, 0.0]], dtype=np.float64),
        surface_mm=[np.zeros(1), np.zeros(1)],
        views={},
    )
    _print_table(SequenceIdentity("form-hoi", ("seq",)), alignment)
    out = capsys.readouterr().out
    assert "[ok, 1 frames]" in out and "0.0, 0.0, 0.0" in out
    assert "[failed, 1 frames]" in out and "200.0, 0.0, 0.0" in out


def test_soma_params_reject_non_finite_and_mismatched_identity_rows(tmp_path: Path) -> None:
    """Catches P1-11: zero-row, mismatched-row, or NaN body parameters must be rejected at load."""
    from dataforge.datasets.form_hoi_body import read_soma_params

    # Mismatched identity row count (1 row vs 3 pose rows)
    bad = tmp_path / "bad_id.npz"
    soma_npz(bad, frames=3, identity_coeffs=np.zeros((1, 45), dtype=np.float32))
    with pytest.raises(ValueError, match="disagrees with 3"):
        read_soma_params(bad)

    # NaN in poses
    nan_poses = np.zeros((2, 77, 3), dtype=np.float32)
    nan_poses[0, 0, 0] = np.nan
    bad_nan = tmp_path / "bad_nan.npz"
    soma_npz(bad_nan, frames=2, poses=nan_poses)
    with pytest.raises(ValueError, match="non-finite"):
        read_soma_params(bad_nan)


def test_mhr_mesh_rejects_floating_point_faces(tmp_path: Path) -> None:
    """Catches P1-11: floating-point faces like [-0.9, 1.9, 2.5] must not silently cast to [0, 1, 2]."""
    from dataforge.datasets.form_hoi_body import read_mhr_mesh

    path: Path = tmp_path / "mhr_mesh_mv.pt"
    torch.save(
        {
            "pred_vertices": torch.zeros((2, 18439, 3), dtype=torch.float32),
            "faces": torch.tensor([[-0.9, 1.9, 2.5]] * 36874, dtype=torch.float32),
        },
        path,
    )
    with pytest.raises(ValueError, match="faces must be integer"):
        read_mhr_mesh(path)


@pytest.mark.integration
def test_probe_episode_shipped_mhr_mesh_is_the_forward_of_the_shipped_params() -> None:
    """Catches a release whose ``mhr_mesh_mv.pt`` is not the MHR forward of its ``mhr_params_mv.pt`` (the ``mhr`` layer
    ships the params and ``dataforge-form-hoi-check`` measures the shipped mesh, so the two must agree), and SOMA off MHR (median surface distance
    under 10 mm). The forward: MHR lod1 TorchScript, centimetres, Y-up, so ``world = diag(1, -1, -1) @ out / 100``."""
    pytest.importorskip("soma", reason="py-soma-x is only in the dataforge-soma-x environments")
    if not (FORM_HOI_PROBE / "mhr_mesh_mv.pt").is_file():
        pytest.skip(f"needs the extracted FORM-HOI probe episode at {FORM_HOI_PROBE} (FORM_HOI_PROBE_EPISODE)")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    from dataforge.apis.form_hoi_check import surface_distance_mm
    from dataforge.datasets.form_hoi_body import SOMA_LOD, mhr_track, read_mhr_mesh, read_mhr_params, read_soma_params, world_from_model
    from dataforge.datasets.form_hoi_forward import SOMA_X_FILES, soma_track
    from dataforge.soma_x import SOMA_X_REPO_ID, SOMA_X_REVISION

    try:
        assets = Path(snapshot_download(SOMA_X_REPO_ID, revision=SOMA_X_REVISION, allow_patterns=list(SOMA_X_FILES), local_files_only=True))
    except LocalEntryNotFoundError:
        pytest.skip(f"needs {SOMA_X_REPO_ID}@{SOMA_X_REVISION[:12]} in the Hugging Face cache")
    params = read_mhr_params(FORM_HOI_PROBE / "mhr_params_mv.pt")
    mhr = mhr_track(params, read_mhr_mesh(FORM_HOI_PROBE / "mhr_mesh_mv.pt"))
    model = torch.jit.load(str(assets / "MHR" / "mhr_model_lod1.pt"), map_location="cuda")
    expression_dims: int = 72  # MHR's face expression coefficients; the release ships none
    with torch.no_grad():
        for start in range(0, len(params.model_params), 256):
            pose = torch.from_numpy(params.model_params[start : start + 256]).cuda()
            identity = torch.from_numpy(params.shape_params[None]).cuda().expand(len(pose), -1)
            out_cm = model(identity, pose, torch.zeros(len(pose), expression_dims, device="cuda"))[0].float().cpu().numpy()
            assert np.abs(world_from_model(out_cm / np.float32(100.0)) - mhr.vertices[start : start + 256]).max() < 1e-5
    obj_faces = [line.split()[1:4] for line in (assets / "MHR" / "base_body_lod1.obj").read_text().splitlines() if line.startswith("f ")]
    assert np.array_equal(np.array([[int(corner.split("/")[0]) - 1 for corner in face] for face in obj_faces]), mhr.faces)
    soma = soma_track(read_soma_params(FORM_HOI_PROBE / "soma_params.npz"), assets=assets, lod="low", device="cuda")
    layer = soma_track(read_soma_params(FORM_HOI_PROBE / "soma_params.npz"), assets=assets, lod=SOMA_LOD, device="cuda")
    assert (layer.lod, layer.vertices.shape[1], len(layer.faces)) == ("xlo", 612, 1220)  # the soma layer's default detail
    assert np.median(surface_distance_mm(soma.vertices[0], soma.faces, mhr.vertices[0], mhr.faces)) < 10.0


def run_body_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **overrides: object) -> list[str]:
    """``dataforge-form-hoi-body`` over ``tmp_path/raw/form-hoi`` into ``tmp_path/rrd`` with a stand-in SOMA forward (5-frame
    tetrahedra); returns the models posed."""
    pytest.importorskip("soma", reason="the step imports py-soma-x, only in the dataforge-soma-x environments")
    from dataforge.apis import form_hoi_body as step

    posed: list[str] = []

    def forward(_params: object, **_options: object) -> BodyTrack:
        posed.append("soma")
        return tetra_track(5, "soma")

    monkeypatch.setenv("DATAFORGE_RAW_ROOT", str(tmp_path / "raw"))
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "rrd"))
    monkeypatch.setattr(step, "soma_x_assets", lambda assets: tmp_path)
    monkeypatch.setattr(step, "read_soma_params", lambda path: None)
    monkeypatch.setattr(step, "soma_track", forward)
    step.main(step.Config(device="cpu", **overrides))  # pyrefly: ignore[bad-argument-type]
    return posed


def test_body_step_lists_episodes_not_download_leftovers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches the step listing every directory under the raw root: the download leaves ``manifest/``, ``data/`` and
    ``.cache/`` beside the episodes, and ``.cache`` sorted first and stopped the run before any episode."""
    episode: Path = make_episode(tmp_path / "raw" / "form-hoi")
    for leftover in ("manifest", "data", ".cache/huggingface"):
        (tmp_path / "raw" / "form-hoi" / leftover).mkdir(parents=True)
    (tmp_path / "raw" / "form-hoi" / "manifest" / "archives.parquet").write_bytes(b"")
    assert run_body_step(tmp_path, monkeypatch) == ["soma"]
    assert [path.relative_to(tmp_path / "rrd").as_posix() for path in (tmp_path / "rrd").rglob("*.rrd")] == [f"soma/form-hoi__{episode.name}.rrd"]


def test_body_step_reads_the_root_it_is_given(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches N-P1-1: the step read ``DATAFORGE_RAW_ROOT``'s FORM-HOI directory whatever root the tier converted under, wrote
    nothing for the tier's episodes and exited 0."""
    episode: Path = make_episode(tmp_path / "elsewhere")
    assert run_body_step(tmp_path, monkeypatch, root=tmp_path / "elsewhere") == ["soma"]
    assert (tmp_path / "rrd" / "soma" / f"form-hoi__{episode.name}.rrd").is_file()


def test_body_step_writes_no_alignment_number(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches a pipeline run measuring alignment (80x slower per segment) or writing numbers that would read as measured:
    the layer says ``alignment_measured=False`` and holds no other property (``dataforge-form-hoi-check`` measures)."""
    episode: Path = make_episode(tmp_path / "raw" / "form-hoi")
    run_body_step(tmp_path, monkeypatch)
    properties = recording_properties(read_back(tmp_path / "rrd" / "soma" / f"form-hoi__{episode.name}.rrd"), "soma")
    assert properties == {"model": "soma", "lod": "xlo", "num_vertices": 4, "num_faces": 4, "alignment_measured": False}


def test_body_step_never_rewrites_an_existing_layer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches an existing layer rewritten in place: a valid ``soma`` layer is skipped untouched, and a stale-LOD layer
    triggers a new versioned file beside it without modifying the registered inode."""
    episode: Path = make_episode(tmp_path / "raw" / "form-hoi")
    soma: Path = tmp_path / "rrd" / "soma" / f"form-hoi__{episode.name}.rrd"
    assert run_body_step(tmp_path, monkeypatch) == ["soma"]
    inode: int = soma.stat().st_ino
    original: bytes = soma.read_bytes()
    assert run_body_step(tmp_path, monkeypatch) == []
    assert soma.read_bytes() == original and soma.stat().st_ino == inode

    # Stale LOD (low vs expected xlo) writes a new version beside the old file without rewriting the old inode.
    stale_dir = tmp_path / "stale"
    ep2: Path = make_episode(stale_dir / "raw" / "form-hoi")
    old_soma: Path = stale_dir / "rrd" / "soma" / f"form-hoi__{ep2.name}.rrd"
    old_soma.parent.mkdir(parents=True)
    with rr.RecordingStream("test", recording_id=f"form-hoi__{ep2.name}") as rec:
        rec.save(old_soma, write_footer=True)
        rec.send_property("soma", rr.AnyValues(lod="low"))
        rr.send_columns("/world/gt/body/soma/joints", indexes=[rr.TimeColumn("video_time", duration=[0.0])], columns=rr.Scalars.columns(scalars=[0.0]), recording=rec)
    old_inode: int = old_soma.stat().st_ino
    old_bytes: bytes = old_soma.read_bytes()
    assert run_body_step(stale_dir, monkeypatch) == ["soma"]
    assert old_soma.stat().st_ino == old_inode and old_soma.read_bytes() == old_bytes
    assert list((stale_dir / "rrd" / "soma").glob(f"v*/form-hoi__{ep2.name}.rrd"))


@pytest.mark.integration
def test_probe_episode_check_measures_the_bodies_on_the_masks() -> None:
    """Catches the check measuring against the wrong frames or views: on the probe episode SOMA sits on the shipped MHR
    mesh (median surface distance under 10 mm) and both cover the human masks (median IoU over 0.75 in every view). The
    bands hold at SOMA ``low``; the layer's ``xlo`` is a coarse proxy (15 mm, IoU 0.68-0.74 on smoke; docs/form-hoi.md)."""
    pytest.importorskip("soma", reason="py-soma-x is only in the dataforge-soma-x environments")
    if not (FORM_HOI_PROBE / "mhr_mesh_mv.pt").is_file():
        pytest.skip(f"needs the extracted FORM-HOI probe episode at {FORM_HOI_PROBE} (FORM_HOI_PROBE_EPISODE)")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    from dataforge.apis.form_hoi_check import Config, check_episode
    from dataforge.datasets.form_hoi_forward import SOMA_X_FILES
    from dataforge.datasets.form_hoi_source import read_episode
    from dataforge.soma_x import SOMA_X_REPO_ID, SOMA_X_REVISION

    try:
        assets = Path(snapshot_download(SOMA_X_REPO_ID, revision=SOMA_X_REVISION, allow_patterns=list(SOMA_X_FILES), local_files_only=True))
    except LocalEntryNotFoundError:
        pytest.skip(f"needs {SOMA_X_REPO_ID}@{SOMA_X_REVISION[:12]} in the Hugging Face cache")
    episode = read_episode(FORM_HOI_PROBE)
    alignment = check_episode(Config(stride=40, soma_lod="low"), episode, assets)
    assert alignment.frames.tolist() == list(range(0, episode.count, 40))
    assert np.median(np.concatenate(alignment.surface_mm)) < 10.0
    assert len(alignment.views) == 2 * len(episode.cameras)
    assert all(np.median(agreement.iou) > 0.75 for agreement in alignment.views.values())
