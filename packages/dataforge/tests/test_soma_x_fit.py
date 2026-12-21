"""SOMA-X hands fitted to MANO hands by somafit (GPU and CPU) as dataforge runs it: simplecv-posed hands and real GSI rows
against upstream, and the hand_mesh rows the soma_x step writes from them. somafit's own tests: packages/somafit/tests."""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from jaxtyping import Float32
from numpy import ndarray

if TYPE_CHECKING:
    from somafit import Device, Side

pytest.importorskip("soma", reason="SOMA-X is installed in the dataforge-soma-x environments only")
torch = pytest.importorskip("torch")
somafit = pytest.importorskip("somafit", reason="somafit is installed in the dataforge-soma-x environments only")

from hypothesis import HealthCheck, given, settings  # noqa: E402
from soma_x_fit_helpers import (  # noqa: E402  # pyrefly: ignore[missing-import]
    DEVICES,
    POSE_DIR,
    Case,
    band,
    mano,
    real_cases,
    simplecv_pose,
    simplecv_rotations,
)
from test_gsi_robocap import EPISODE, PublicBucket, bucket, converted  # noqa: E402, F401  # pyrefly: ignore[missing-import]  # bucket: a fixture

from dataforge import soma_x  # noqa: E402


def mano_hands(side: "Side", frames: int) -> tuple[Float32[ndarray, "10"], Float32[ndarray, "n 16 3 3"], Float32[ndarray, "n 3"], Float32[ndarray, "n 778 3"], Float32[ndarray, "n 21 3"]]:
    """Plausible MANO hands (the left with its shape fix): small finger bends about a slowly turning wrist, as somafit takes
    them (betas, rotations, world wrist) and as simplecv's MANO poses them (vertices, joints)."""
    from scipy.spatial.transform import Rotation

    rng: np.random.Generator = np.random.default_rng(3)
    betas: Float32[ndarray, "10"] = rng.normal(scale=0.5, size=10).astype(np.float32)
    orient: Float32[ndarray, "n 3"] = Rotation.from_euler("xyz", np.stack([np.linspace(0, 0.5, frames)] * 3, axis=1)).as_rotvec().astype(np.float32)
    fingers: Float32[ndarray, "n 45"] = rng.normal(scale=0.25, size=(frames, 45)).astype(np.float32)
    poses: Float32[ndarray, "n 48"] = np.concatenate([orient, fingers], axis=1)
    vertices, joints = simplecv_pose(side, True, betas, poses, np.tile(np.array([0.4, 0.1, 0.2], dtype=np.float32), (frames, 1)), pca=False)
    return betas, simplecv_rotations(side, True, betas, poses, pca=False), joints[:, 0], vertices, joints


@pytest.mark.integration
@pytest.mark.usefixtures("gpu_and_assets")
def test_a_row_without_a_source_hand_stays_empty_and_keeps_nan_errors() -> None:
    from dataforge.apis.soma_x import fit_hand
    from dataforge.soma_x_fit import HandFitter, mano_model

    betas, rotations, wrist, _, joints = mano_hands("right", 8)
    present = np.ones(10, dtype=bool)
    present[[3, 7]] = False
    hand = soma_x.SourceHand(
        side="right", times_ns=np.arange(10, dtype=np.int64), frame_indices=np.arange(10, dtype=np.int64), present=present, betas=betas,
        rotations=rotations, wrist=wrist, keypoints=joints, fix_left_shapedirs=True,
        source=soma_x.HandSource(model="MANO", encoding={}, temporal={"betas": np.zeros((10, 10), dtype=np.float32)}),
    )  # fmt: skip
    fit = fit_hand(HandFitter("right", mano_model=mano_model("right"), fix_left_shapedirs=False), hand)

    assert fit.trusted.tolist() == present.tolist()
    assert np.isnan(fit.fit_error_mm[~present]).all() and np.isfinite(fit.fit_error_mm[present]).all()
    assert len(fit.vertices) == present.sum()


@pytest.mark.integration
@pytest.mark.usefixtures("gpu_and_assets")
def test_the_step_reads_ahead_and_writes_behind_and_keeps_one_timing_record_per_segment(
    bucket: PublicBucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Reads and writes overlap the GPU fit on their own threads; every segment still gets its layer and one timing record."""
    from dataforge.apis import soma_x as step
    from dataforge.timing import ConvertRecord, load_records

    out: Path = tmp_path / "out"
    converted(bucket, tmp_path / "raw", out, monkeypatch)
    step.main(step.Config(dataset="gsi-robocap", output_root=out))
    assert (out / f"hand_mesh/gsi-robocap__{EPISODE}.rrd").is_file()
    [record] = load_records(out / "timing/soma_x.jsonl", ConvertRecord)
    assert record.error is None and {"read", "fit:left", "fit:right"} <= set(record.stage_s)


def test_the_bench_fails_on_a_hand_out_of_band_and_its_copy_keeps_absent_fields_absent(capsys: pytest.CaptureFixture[str]) -> None:
    """The accuracy bench printed its failing hands and exited 0; it now exits with a failure after printing all of them.
    Its GPU-copy option kept an absent ``mano_joints`` as a zero-dimensional object array; it now stays None."""
    import dataclasses

    from somafit import Fitted

    from dataforge.apis.soma_x_bench import compare, copied, report_bands

    rng: np.random.Generator = np.random.default_rng(0)
    fitted = Fitted(
        rotations=np.zeros((3, 25, 3), dtype=np.float32),
        root_translation=rng.normal(size=(3, 3)).astype(np.float32),
        vertices=rng.normal(scale=0.05, size=(3, 134, 3)).astype(np.float32),
        joints=rng.normal(scale=0.05, size=(3, 25, 3)).astype(np.float32),
        joint_rotations=np.broadcast_to(np.eye(3, dtype=np.float32), (3, 25, 3, 3)).copy(),
        fit_error_mm=np.full(3, 1.5, dtype=np.float32),
    )
    joint: Float32[ndarray, "3"] = np.ones(3, dtype=np.float32)
    good = compare(fitted, fitted, new_joint_error_mm=joint, ref_joint_error_mm=joint)
    worse = compare(dataclasses.replace(fitted, fit_error_mm=fitted.fit_error_mm + np.float32(1.0)), fitted, new_joint_error_mm=joint, ref_joint_error_mm=joint)

    report_bands({"gpu": [good, good], "cpu": [good, good]}, ["left, 3 frames", "right, 3 frames"])
    with pytest.raises(SystemExit) as failed:
        report_bands({"gpu": [good, worse], "cpu": [worse, good]}, ["left, 3 frames", "right, 3 frames"])
    assert failed.value.code == "out of band: gpu 1/2, cpu 1/2 hands", "a message: Python exits with status 1"
    printed: str = capsys.readouterr().out
    assert "out of band: hand 1 (right, 3 frames)" in printed and "out of band: hand 0 (left, 3 frames)" in printed

    copy = copied(fitted)
    assert copy.mano_joints is None and np.array_equal(copy.vertices, fitted.vertices) and not np.shares_memory(copy.vertices, fitted.vertices)
    with_joints = copied(dataclasses.replace(fitted, mano_joints=np.zeros((3, 21, 3), dtype=np.float32)))
    assert with_joints.mano_joints is not None and with_joints.mano_joints.shape == (3, 21, 3)


@pytest.mark.integration
@pytest.mark.usefixtures("soma_x_assets")
def test_the_rest_wrist_is_simplecvs() -> None:
    """``ManoModel.rest_joints(betas)[0]``: what a source that ships MANO's ``transl`` adds to it (somafit's ``wrist``)."""
    from simplecv.ops.mano.mano_np import MANOLayerNP

    betas = np.linspace(-2.0, 2.0, 10, dtype=np.float32)
    for side, fix in (("left", True), ("left", False), ("right", False)):
        rest = mano(side, fix).rest_joints(betas)
        assert np.abs(rest[0] - MANOLayerNP(side=side, betas=betas, use_pca=False, fix_left_shapedirs=fix).root_trans[0]).max() < 1e-7  # type: ignore[arg-type]


@pytest.mark.integration
@pytest.mark.skipif(POSE_DIR is None or not POSE_DIR.is_dir(), reason="needs GSI pose layers in $SOMAFIT_POSE_DIR")
@pytest.mark.usefixtures("gpu_and_assets")
@pytest.mark.parametrize("device", DEVICES)
@settings(deadline=None, max_examples=12, suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
@given(case=real_cases())
def test_real_gsi_rows_with_noise_stay_in_band(device: "Device", case: Case) -> None:
    """somafit (``band.check``) on GSI rows as dataforge's reader returns them, posed by simplecv for upstream."""
    report = band(device, case)
    assert report.ok, f"{device} out of band on {case!r}: {report.summary()}"
