"""SOMA-X bodies from SMPL-X: the error definitions, the logged layer and its validation, the solver, and the fit itself."""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import rerun as rr
from conftest import column_rows, read_back, recording_properties, static_values

from dataforge import schema
from dataforge.clocks import frame_times
from dataforge.datasets.assemblyhands_x import SOMA_PATH, AssemblyhandsXDataset
from dataforge.layer_validation import layer_problem
from dataforge.soma_body import EYEBALL, REGIONS, ErrorStats, SomaBodyFit, SomaSkeleton, joint_errors_mm, log_soma_body, smplx_vertex_regions

if TYPE_CHECKING:
    from dataforge.soma_body_fit import SmplxToSoma

FRAMES: np.ndarray = np.array([263, 265, 267], dtype=np.int64)
"""Label frames of the 60 Hz clock: a step of 2 from an odd start, as the release has them."""


def test_a_vertex_belongs_to_the_part_of_its_heaviest_joint() -> None:
    weights: np.ndarray = np.zeros((8, 55), dtype=np.float64)
    for vertex, joint in enumerate((0, 12, 18, 20, 54, 15, 11, 23)):  # pelvis, neck, elbow, wrist, thumb tip, head, foot, eyeball
        weights[vertex, joint] = 0.6
        weights[vertex, 1] += 0.4  # a lighter leg weight does not count
    assert [REGIONS[index] for index in smplx_vertex_regions(weights)[:7]] == ["body", "body", "body", "hands", "hands", "head", "legs"]
    assert smplx_vertex_regions(weights)[7] == EYEBALL


def test_joint_error_ignores_a_constant_offset_in_the_bones_frame_and_keeps_a_real_one() -> None:
    """The offset turns with the bone: removing it in world axes would report the turn as an error."""
    from scipy.spatial.transform import Rotation

    frames: np.ndarray = Rotation.from_euler("z", [[0.0], [90.0], [180.0]], degrees=True).as_matrix().astype(np.float32)[:, None]
    fitted: np.ndarray = np.zeros((3, 1, 3), dtype=np.float32)
    source: np.ndarray = np.einsum("tpij,j->tpi", frames, np.array([0.03, 0.0, 0.0])).astype(np.float32)
    source[2, 0, 2] += 0.005
    raw, left = joint_errors_mm(source, fitted, frames)
    np.testing.assert_allclose(raw[:, 0], [30.0, 30.0, 30.414], atol=1e-2)
    np.testing.assert_allclose(left[:, 0], [0.0, 0.0, 5.0], atol=1e-3)


def tetra_fit(rows: int = 3) -> tuple[SomaBodyFit, SomaSkeleton]:
    """A tetrahedron that moves 1 cm along x per row, with 77 joints and errors that name their row and region."""
    corners: np.ndarray = np.array([[0, 0, 1], [0.1, 0, 1], [0, 0.1, 1], [0, 0, 1.1]], dtype=np.float32)
    shift: np.ndarray = np.arange(rows, dtype=np.float32)[:, None, None] * np.array([0.01, 0, 0], dtype=np.float32)
    per_region: np.ndarray = (np.arange(rows)[:, None] * 10 + np.arange(4)[None]).astype(np.float32)
    stats = {region: ErrorStats(1.0 + index, 2.0 + index, 3.0 + index) for index, region in enumerate(REGIONS)}
    fit: SomaBodyFit = SomaBodyFit(
        identity=np.arange(10, dtype=np.float32),
        rotations=np.random.default_rng(0).normal(size=(rows, 77, 3)).astype(np.float32),
        root_translation=np.random.default_rng(1).normal(size=(rows, 3)).astype(np.float32),
        vertices=corners + shift,
        joints=np.zeros((rows, 77, 3), dtype=np.float32),
        fit_error_mm=np.array([2.0, 3.0, 9.0], dtype=np.float32)[:rows],
        vertex_error_mm=per_region,
        xlo_surface_mm=per_region + 100,
        joint_error_mm=per_region + 200,
        vertex_stats=stats,
        xlo_surface_stats={region: ErrorStats(11.0, 12.0, 13.0) for region in REGIONS},
        joint_stats=stats,
        joint_raw_mm=dict.fromkeys(REGIONS, 40.0),
    )
    faces: np.ndarray = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.uint32)
    return fit, SomaSkeleton(faces=faces, joint_names=tuple(f"J{joint}" for joint in range(77)), links=((0, 1), (1, 2)))


def write_layer(target: Path, *, times_ns: np.ndarray, frames: np.ndarray = FRAMES) -> SomaBodyFit:
    fit, skeleton = tetra_fit()
    with rr.RecordingStream("test", recording_id="r", send_properties=False) as recording:
        recording.save(target, write_footer=True)
        log_soma_body(recording, SOMA_PATH, fit=fit, skeleton=skeleton, times_ns=times_ns, frame_indices=frames, lod="xlo", fit_lod="low")
    return fit


def test_the_layer_holds_mesh_joints_parameters_and_errors_at_the_label_frames(tmp_path: Path) -> None:
    fit: SomaBodyFit = write_layer(tmp_path / "soma.rrd", times_ns=frame_times(FRAMES, 60))
    store = read_back(tmp_path / "soma.rrd")
    params: str = f"{SOMA_PATH}/params"
    for column, expected in (
        (f"{params}:rotations", fit.rotations.reshape(3, 1, 231)),
        (f"{params}:root_translation", fit.root_translation[:, None]),
        (f"{params}:hands_vertex_error_mm", [[1.0], [11.0], [21.0]]),
        (f"{params}:legs_xlo_surface_mm", [[103.0], [113.0], [123.0]]),
        (f"{params}:head_joint_error_mm", [[202.0], [212.0], [222.0]]),
        (f"{SOMA_PATH}/mesh:Mesh3D:vertex_positions", fit.vertices),
        (f"{SOMA_PATH}/joints:Points3D:positions", fit.joints),
    ):
        rows = column_rows(store, column)
        assert rows[schema.TIMELINE].cast("int64").to_pylist() == [4383333333, 4416666667, 4450000000]  # frame / 60 s
        np.testing.assert_array_equal(np.array(rows[column].to_pylist(), dtype=np.float32), np.asarray(expected, dtype=np.float32))
    static: dict[str, object] = static_values(store, params)
    assert "absolute" in str(static["rotation_encoding"])
    properties: dict[str, object] = recording_properties(store, "soma")
    assert (properties["lod"], properties["fit_lod"]) == ("xlo", "low")
    assert properties["fit_error_mm_max"] == 9.0
    assert (properties["hands_vertex_error_mm_mean"], properties["hands_xlo_surface_mm_mean"]) == (2.0, 11.0)
    assert "correspondence" in str(properties["vertex_error"]) and "surface distance" in str(properties["xlo_surface"])


def test_validation_takes_the_label_frames_and_refuses_other_rows_or_the_row_number_as_time(tmp_path: Path) -> None:
    spec = AssemblyhandsXDataset.gpu_layer_specs["soma"]
    good, wrong_clock, repeated = tmp_path / "good.rrd", tmp_path / "clock.rrd", tmp_path / "repeated.rrd"
    twice: np.ndarray = np.array([263, 263, 265], dtype=np.int64)
    write_layer(repeated, times_ns=frame_times(twice, 60), frames=twice)
    write_layer(good, times_ns=frame_times(FRAMES, 60))
    write_layer(wrong_clock, times_ns=frame_times(np.arange(3, dtype=np.int64), 30))
    assert layer_problem(good, recording_id="r", spec=spec, expected_frames=FRAMES) is None
    assert layer_problem(good, recording_id="r", spec=spec) is None  # as dataforge-tier checks it, without the labels
    assert "repeated frames" in str(layer_problem(repeated, recording_id="r", spec=spec))
    assert "3 rows, not the 4 label frames" in str(layer_problem(good, recording_id="r", spec=spec, expected_frames=np.array([263, 265, 267, 269])))
    assert "mismatched video_time" in str(layer_problem(wrong_clock, recording_id="r", spec=spec, expected_frames=FRAMES))


def test_the_solver_takes_a_good_system_and_survives_a_bad_one() -> None:
    pytest.importorskip("soma", reason="SOMA-X is installed in the dataforge-soma-x environments only")
    import torch

    from dataforge.soma_body_fit import solve_normal_equations

    good: torch.Tensor = torch.tensor([[4.0, 1.0], [1.0, 3.0]])
    singular: torch.Tensor = torch.tensor([[1.0, 1.0], [1.0, 1.0]])  # needs damping
    broken: torch.Tensor = torch.full((2, 2), torch.nan)
    rhs: torch.Tensor = torch.tensor([[1.0, 2.0], [1.0, 1.0], [1.0, 1.0]])
    step: torch.Tensor = solve_normal_equations(torch.stack([good, singular, broken]), rhs)
    np.testing.assert_allclose(step[0], [1 / 11, 7 / 11], atol=1e-6)
    np.testing.assert_allclose(step[1], [0.5, 0.5], atol=1e-3)
    assert step[2].tolist() == [0.0, 0.0]


def test_surface_distance_is_to_the_triangle_not_to_its_corners_and_follows_a_moved_mesh() -> None:
    pytest.importorskip("soma", reason="SOMA-X is installed in the dataforge-soma-x environments only")
    import torch

    from dataforge.soma_body_fit import SurfaceDistance

    triangle: torch.Tensor = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    points: torch.Tensor = torch.tensor([[1.0, 1.0, 0.5], [-2.0, 0.0, 0.0]])
    distance = SurfaceDistance(torch.tensor([[0, 1, 2]]))
    np.testing.assert_allclose(distance(points.expand(2, -1, -1), torch.stack([triangle, triangle + torch.tensor([0.0, 0.0, 1.0])]))[:, 0], [0.5, 0.5], atol=1e-6)
    np.testing.assert_allclose(distance(points[None], triangle[None] - torch.tensor([0.0, 0.0, 2.0])), [[2.5, 8**0.5]], atol=1e-6)


def test_region_errors_agree_with_the_plain_statistics() -> None:
    pytest.importorskip("soma", reason="SOMA-X is installed in the dataforge-soma-x environments only")
    import torch

    from dataforge.soma_body_fit import RegionErrors

    errors: np.ndarray = np.random.default_rng(0).gamma(2.0, 5.0, size=(40, 500)).astype(np.float32)
    regions: np.ndarray = np.arange(500) % 5 - 1  # -1 counts nowhere
    total: RegionErrors = RegionErrors(torch.from_numpy(regions))
    for start in (0, 16):
        total.add(torch.from_numpy(errors[start : 16 if start == 0 else 40]))
    for index, region in enumerate(REGIONS):
        part: np.ndarray = errors[:, regions == index]
        stats: ErrorStats = total.stats()[region]
        assert (stats.mean, stats.max) == (pytest.approx(part.mean(), rel=1e-5), pytest.approx(part.max()))
        assert stats.p95 == pytest.approx(np.percentile(part, 95), abs=0.05)
        np.testing.assert_allclose(np.concatenate(total.rows)[:, index], part.mean(axis=1), rtol=1e-5)


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def fitter(request: pytest.FixtureRequest) -> "SmplxToSoma":
    """The real fit on each device; skips without the pinned model files (never downloads)."""
    pytest.importorskip("soma", reason="SOMA-X is installed in the dataforge-soma-x environments only")
    import torch
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    from dataforge import soma_x
    from dataforge.datasets.assemblyhands_x import AssemblyhandsXConfig
    from dataforge.smplx_body import V1_1_NEUTRAL
    from dataforge.soma_body_fit import SOMA_X_FILES, SmplxToSoma

    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    model: Path = V1_1_NEUTRAL.local(AssemblyhandsXConfig().model_root)
    if not model.is_file():
        pytest.skip(f"needs SMPL-X v1.1 neutral at {model} (dataforge-download assemblyhands-x, or DATAFORGE_RAW_ROOT)")
    try:
        assets: str = snapshot_download(soma_x.SOMA_X_REPO_ID, revision=soma_x.SOMA_X_REVISION, allow_patterns=list(SOMA_X_FILES), local_files_only=True)
    except LocalEntryNotFoundError:
        pytest.skip(f"needs {soma_x.SOMA_X_REPO_ID}@{soma_x.SOMA_X_REVISION[:12]} in the Hugging Face cache")
    if not (Path(assets) / "SMPLX/SOMA_wrap.obj").is_file():
        pytest.skip(f"needs SMPLX/ of {soma_x.SOMA_X_REPO_ID} in the Hugging Face cache")
    return SmplxToSoma(model, num_betas=10, device=request.param)


@pytest.mark.integration
def test_the_fit_follows_a_moving_body_and_its_logged_parameters_give_the_mesh(fitter: "SmplxToSoma") -> None:
    """Bends arms and fingers while the body walks and turns; the errors stay in the band measured on the release."""
    import torch

    from dataforge.datasets.assemblyhands_x import AssemblyhandsXConfig
    from dataforge.smplx_body import V1_1_NEUTRAL, pose_batches, smplx_layer

    rows: int = 6
    sweep: np.ndarray = np.linspace(0.0, 1.0, rows, dtype=np.float32)
    pose: np.ndarray = np.zeros((rows, 165), dtype=np.float32)
    pose[:, 1] = 2.5 * sweep  # turn about the vertical
    pose[:, 3 * 18 + 1], pose[:, 3 * 19 + 1] = -1.2 * sweep, 1.2 * sweep  # elbows
    pose[:, 75:165] = 0.2 * sweep[:, None]
    transl: np.ndarray = np.stack([sweep, np.full(rows, 0.9, dtype=np.float32), -sweep], axis=1)
    betas: np.ndarray = np.linspace(-1.0, 1.0, 10, dtype=np.float32)
    layer = smplx_layer(V1_1_NEUTRAL.local(AssemblyhandsXConfig().model_root), num_betas=10, flat_hand_mean=False)
    batches = list(pose_batches(layer, betas=betas, pose=pose, transl=transl, batch_rows=4))
    fit: SomaBodyFit = fitter.fit(betas, batches)
    assert fit.vertices.shape == (rows, 612, 3)
    assert fit.vertex_stats["hands"].mean < 4.0 and fit.vertex_stats["head"].mean < 4.0
    assert fit.vertex_stats["body"].mean < 20.0 and fit.vertex_stats["legs"].mean < 20.0
    assert fit.joint_stats["hands"].mean < 3.0
    np.testing.assert_allclose(fitter.pose(fitter.xlo, fit.rotations, fit.root_translation).vertices.cpu(), fit.vertices, atol=1e-6)
    # The measured error is the logged parameters': posed at low they land where the inversion said.
    low: np.ndarray = fitter.pose(fitter.low, fit.rotations, fit.root_translation).vertices.cpu().numpy()
    source: torch.Tensor = torch.from_numpy(np.concatenate([batch.vertices for batch in batches])).to(fitter.device)
    errors: np.ndarray = np.linalg.norm(low - fitter.inversion.transfer_to_soma(source).cpu().numpy(), axis=-1) * 1000
    hands: np.ndarray = (fitter.low_regions == REGIONS.index("hands")).cpu().numpy()
    np.testing.assert_allclose(errors[:, hands].mean(axis=1), fit.vertex_error_mm[:, 1], atol=0.05)


def test_the_step_goes_on_after_a_failed_sequence_and_skips_a_valid_layer_next_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The step around a stand-in fit: which layers it writes, records and leaves alone."""
    pytest.importorskip("soma", reason="SOMA-X is installed in the dataforge-soma-x environments only")
    from test_assemblyhands_x import SEQUENCES, label_arrays, write_labels

    from dataforge.apis import assemblyhands_x_soma as step
    from dataforge.datasets.assemblyhands_x_source import LABEL_DIR
    from dataforge.timing import ConvertRecord, load_records

    broken: list[bool] = [True]

    class Fitter:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self.skeleton: SomaSkeleton = tetra_fit()[1]

        def fit(self, betas: np.ndarray, batches: object) -> SomaBodyFit:
            if broken and broken.pop():
                raise RuntimeError("no fit")
            return tetra_fit()[0]

    monkeypatch.setattr(step, "SmplxToSoma", Fitter)
    monkeypatch.setattr(step, "posed_batches", lambda *_args, **_kwargs: iter(()))
    out: Path = tmp_path / "tier/assemblyhands-x"
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(out))
    for sequence in SEQUENCES[:2]:
        write_labels(tmp_path / "raw" / LABEL_DIR / f"{sequence}.npz", label_arrays(rows=3))
        base: Path = tmp_path / f"tier/assembly101/base/assembly101__{sequence}.rrd"
        base.parent.mkdir(parents=True, exist_ok=True)
        base.touch()
    config = step.Config(root=tmp_path / "raw", model_root=tmp_path, device="cpu")
    layers: list[Path] = [out / f"soma/assembly101__{sequence}.rrd" for sequence in SEQUENCES[:2]]

    with pytest.raises(SystemExit, match=rf"1 of 2 sequence\(s\) failed: assembly101__{SEQUENCES[0]}"):
        step.main(config)
    assert [layer.is_file() for layer in layers] == [False, True]
    first: list[ConvertRecord] = load_records(out / "timing/soma_x.jsonl", ConvertRecord)
    assert [record.error for record in first] == ["RuntimeError: no fit", None]
    assert first[1].layer_bytes == {"soma": layers[1].stat().st_size}

    written: int = layers[1].stat().st_mtime_ns
    step.main(config)
    assert layers[0].is_file() and layers[1].stat().st_mtime_ns == written
    assert f"assembly101__{SEQUENCES[1]}: soma exists, skipped" in capsys.readouterr().out
    assert len(load_records(out / "timing/soma_x.jsonl", ConvertRecord)) == 3
