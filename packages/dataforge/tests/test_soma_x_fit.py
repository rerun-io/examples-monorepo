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
from hypothesis import strategies as st  # noqa: E402
from soma_x_fit_helpers import (  # noqa: E402  # pyrefly: ignore[missing-import]
    DEVICES,
    PCA_LIMITS,
    POSE_DIR,
    Case,
    band,
    fitter,
    mano,
    needs,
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
@pytest.mark.parametrize("device", ["gpu", "cpu"])
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.usefixtures("gpu_and_assets")
def test_a_fit_lands_within_the_trust_bar_and_its_joints_on_manos(side: "Side", device: "Device") -> None:
    from dataforge.soma_x_fit import HandFitter, mano_model

    betas, rotations, wrist, _, joints = mano_hands(side, 64)
    fitter = HandFitter(side, mano_model=mano_model(side), fix_left_shapedirs=True, device=device)
    fitted = fitter.fit(betas, rotations, wrist)

    assert np.median(fitted.fit_error_mm) < 2.5 and fitted.fit_error_mm.max() < soma_x.MAX_MEDIAN_ERROR_MM
    assert fitted.vertices.shape == (64, 134, 3), "the logged mesh is XLO"
    per_frame: Float32[ndarray, "n"] = fitter.joint_error_mm(fitted, joints)
    assert np.median(per_frame) < 1.5 and per_frame.max() < soma_x.JOINT_FLAG_MM, "with the rigs' offset removed, SOMA-X's joints follow MANO's"


@pytest.mark.integration
@pytest.mark.parametrize("device", ["gpu", "cpu"])
@pytest.mark.usefixtures("gpu_and_assets")
def test_the_steps_fit_stays_in_the_band_of_upstream_soma_x(device: "Device") -> None:
    """somafit against py-soma-x's own PoseInversion (``somafit.upstream``, the fit this step ran before) on the same hands."""
    from somafit.band import check
    from somafit.upstream import UpstreamFitter

    from dataforge.soma_x_fit import HandFitter, mano_model, soma_assets

    betas, rotations, wrist, vertices, joints = mano_hands("left", 64)
    fitter = HandFitter("left", mano_model=mano_model("left"), fix_left_shapedirs=True, device=device)
    upstream = UpstreamFitter("left", mano_model=mano_model("left"), soma_assets=soma_assets(), fix_left_shapedirs=True)
    report = check(fitter, fitter.fit(betas, rotations, wrist), upstream.fit(betas, vertices, wrist), joints)
    assert report.ok, report.summary()
    assert (somafit.FIT_LOD, somafit.LOD) == (soma_x.FIT_LOD, soma_x.LOD), "the layer's properties name somafit's levels"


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
@pytest.mark.usefixtures("soma_x_assets")
@pytest.mark.parametrize("device", DEVICES)
def test_a_missing_source_keypoint_leaves_only_its_row_unscored_and_the_layer_properties_count_the_rest(
    device: "Device", monkeypatch: pytest.MonkeyPatch
) -> None:
    """GSI rows can carry MANO parameters without one of their keypoints. Such a row gets no joint error; the others keep
    theirs, so the layer's joint error percentiles and flagged rows still describe the segment (one NaN used to blank all)."""
    import rerun as rr

    from dataforge.apis import soma_x as step

    needs(device)
    betas, rotations, wrist, _, joints = mano_hands("right", 8)
    joints[3, 4] = np.nan  # the thumb tip (the wrist, joint 0, is the fit's input too)
    hand = soma_x.SourceHand(
        side="right", times_ns=np.arange(8, dtype=np.int64), frame_indices=np.arange(8, dtype=np.int64), present=np.ones(8, dtype=bool),
        betas=betas, rotations=rotations, wrist=wrist, keypoints=joints, fix_left_shapedirs=True,
        source=soma_x.HandSource(model="MANO", encoding={}, temporal={}),
    )  # fmt: skip
    hand_fitter = fitter(device, "right", True)
    fit = step.fit_hand(hand_fitter, hand)

    others = np.arange(8) != 3
    assert np.isnan(fit.joint_error_mm[3]) and np.isfinite(fit.joint_error_mm[others]).all() and np.isfinite(fit.fit_error_mm).all()
    fields: dict[str, object] = {}

    class Recorded(rr.AnyValues):
        """The property fields, as layer_properties hands them to Rerun."""

        def __init__(self, **values: object) -> None:
            fields.update(values)
            super().__init__(**values)  # pyrefly: ignore[bad-argument-type]

    monkeypatch.setattr(rr, "AnyValues", Recorded)
    step.layer_properties({"right": fit}, {"right": hand_fitter.skeleton})
    assert fields["right_joint_error_mm_median"] == pytest.approx(float(np.median(fit.joint_error_mm[others])))
    assert fields["right_joint_error_mm_max"] == pytest.approx(float(fit.joint_error_mm[others].max()))
    assert fields["right_fitted_rows"] == 8 and fields["right_flagged_rows"] == int((fit.joint_error_mm[others] > soma_x.JOINT_FLAG_MM).sum())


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


def test_the_step_keeps_one_write_in_flight_and_freezes_each_segments_time_when_its_write_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A slow writer never builds a queue (memory stays bounded); each record's time ends with its own write."""
    import threading
    import time

    from dataforge.apis import soma_x as step
    from dataforge.identity import SequenceIdentity
    from dataforge.timing import ConvertRecord, load_records

    episodes: list[str] = [f"ep_{index}" for index in range(5)]
    (tmp_path / "pose").mkdir()
    for episode in episodes:
        (tmp_path / f"pose/gsi-robocap__{episode}.rrd").touch()
    events: list[tuple[str, str]] = []
    lock = threading.Lock()

    def log(event: str, target: str) -> None:
        with lock:
            events.append((event, target))

    def fake_read(dataset: object, pose: Path, timer: object) -> list[soma_x.SourceHand]:
        """No hand at all, the episode named by the row's frame index (k = 0 rows of the arrays)."""
        index: int = episodes.index(pose.stem.split("__")[1])
        empty: Float32[ndarray, "0 21 3"] = np.zeros((0, 21, 3), dtype=np.float32)
        return [soma_x.SourceHand(
            side="right", times_ns=np.zeros(1, dtype=np.int64), frame_indices=np.array([index], dtype=np.int64), present=np.zeros(1, dtype=bool),
            betas=np.zeros(10, dtype=np.float32), rotations=np.zeros((0, 16, 3, 3), dtype=np.float32), wrist=np.zeros((0, 3), dtype=np.float32),
            keypoints=empty,
            fix_left_shapedirs=False, source=soma_x.HandSource(model="MANO", encoding={}, temporal={}),
        )]  # fmt: skip

    def fake_fit(fitters: object, hands: list[soma_x.SourceHand], timer: object, *, device: str) -> tuple[dict, dict]:
        log("fit", episodes[int(hands[0].frame_indices[0])])
        return {}, {}

    def fake_write(dataset: object, identity: SequenceIdentity, target: Path, hands: list[soma_x.SourceHand], fitted: object, timer: object) -> None:
        time.sleep(0.05)  # slower than a fit
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
        log("written", episodes[int(hands[0].frame_indices[0])])

    monkeypatch.setattr(step, "read_segment", fake_read)
    monkeypatch.setattr(step, "fit_segment", fake_fit)
    monkeypatch.setattr(step, "write_segment", fake_write)
    step.main(step.Config(dataset="gsi-robocap", output_root=tmp_path))
    for index in range(2, len(episodes)):
        assert events.index(("written", episodes[index - 2])) < events.index(("fit", episodes[index])), "two writes were in flight"
    records: list[ConvertRecord] = load_records(tmp_path / "timing/soma_x.jsonl", ConvertRecord)
    assert sorted(record.recording_id for record in records) == [f"gsi-robocap__{episode}" for episode in episodes]
    assert all(record.error is None and record.total_s < 1.0 for record in records)


def test_each_layers_run_record_starts_with_its_segment_as_its_timing_record_does(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The step times each segment from when its read is queued; the layer's embedded run record used the dataset's start
    instead, so every later layer recorded the time since the step began. Both now start with the segment."""
    import rerun as rr
    from conftest import read_back, recording_properties  # pyrefly: ignore[missing-import]

    from dataforge import paths
    from dataforge.apis import soma_x as step
    from dataforge.identity import SequenceIdentity
    from dataforge.timing import ConvertRecord, load_records

    episodes: list[str] = ["ep_0", "ep_1"]
    (tmp_path / "pose").mkdir()
    for episode in episodes:
        (tmp_path / f"pose/gsi-robocap__{episode}.rrd").touch()
    monkeypatch.setattr(step, "read_segment", lambda dataset, pose, timer: [])
    monkeypatch.setattr(step, "fit_segment", lambda fitters, hands, timer, *, device: ({}, {}))
    monkeypatch.setattr(step, "layer_properties", lambda fits, skeletons: rr.AnyValues(model="SOMA-X"))
    step.main(step.Config(dataset="gsi-robocap", output_root=tmp_path))

    records: dict[str, ConvertRecord] = {record.recording_id: record for record in load_records(tmp_path / "timing/soma_x.jsonl", ConvertRecord)}
    for episode in episodes:
        identity = SequenceIdentity("gsi-robocap", (episode,))
        layer: Path = paths.rrd_path(tmp_path, layer=paths.HAND_MESH_LAYER, identity=identity)
        run: dict[str, object] = recording_properties(read_back(layer), f"run_{paths.HAND_MESH_LAYER}")
        assert run["started_at"] == records[identity.recording_id].started_at, episode


def test_the_bench_fails_on_a_hand_out_of_band_and_its_copy_keeps_absent_fields_absent(capsys: pytest.CaptureFixture[str]) -> None:
    """The accuracy bench printed its failing hands and exited 0; it now exits with a failure after printing all of them.
    Its GPU-copy option kept an absent ``mano_joints`` as a zero-dimensional object array; it now stays None."""
    import dataclasses

    from somafit import Fitted
    from somafit.band import compare

    from dataforge.apis.soma_x_bench import copied, report_bands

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


def test_the_step_selects_segments_by_the_generic_rule_and_refuses_one_that_matches_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``--sequences`` reads like every other verb's (``select_recordings``): a name that matches no pose layer is an error."""
    from dataforge.apis import soma_x as step
    from dataforge.datasets.robocap import RobocapConfig

    monkeypatch.setitem(step.SOURCES, "robocap", step.ManoSource(RobocapConfig, lambda pose: []))  # any dataset; selection happens before reading
    (tmp_path / "pose").mkdir()
    (tmp_path / "pose/robocap__ep_a.rrd").touch()
    with pytest.raises(ValueError, match="ep_missing"):
        step.main(step.Config(dataset="robocap", output_root=tmp_path, sequences=("ep_missing",)))


FLOAT32_NOISE_M: float = 1e-6
"""Largest coordinate difference to simplecv, metres: float32 rounding of hands up to 1 m from the origin (a float32 ulp
at 1 m is 1.2e-7 m; we measured up to 2.4e-7 m)."""


@pytest.mark.integration
@pytest.mark.usefixtures("soma_x_assets")
@pytest.mark.parametrize("device", DEVICES)
@settings(deadline=None, max_examples=24, suppress_health_check=[HealthCheck.too_slow])
@given(
    side=st.sampled_from(["left", "right"]),
    fix=st.booleans(),
    pca=st.booleans(),
    frames=st.sampled_from([1, 7, 64, 300]),
    seed=st.integers(0, 2**32 - 1),
)
def test_somafit_poses_mano_as_simplecv_does(device: "Device", side: "Side", fix: bool, pca: bool, frames: int, seed: int) -> None:
    """Full pose: the 16 rotations as matrices (GSI hands them over so). PCA: 45 coefficients expanded with the mean pose as
    simplecv does and MANO's ``transl`` turned into the world wrist (HO-Cap's convention)."""
    from scipy.spatial.transform import Rotation

    needs(device)
    rng = np.random.default_rng(seed)
    betas = rng.uniform(-3.0, 3.0, size=10).astype(np.float32)
    orient = Rotation.random(frames, random_state=rng).as_rotvec().astype(np.float32)
    transl = rng.uniform(-1.0, 1.0, size=(frames, 3)).astype(np.float32)
    fingers = (rng.uniform(-1.0, 1.0, size=(frames, 45)) * PCA_LIMITS if pca else rng.normal(scale=0.6, size=(frames, 45))).astype(np.float32)
    poses = np.concatenate([orient, fingers], axis=1)
    want_vertices, want_joints = simplecv_pose(side, fix, betas, poses, transl, pca=pca)
    rotations = simplecv_rotations(side, fix, betas, poses, pca=pca)
    wrist = (transl + mano(side, fix).rest_joints(betas)[0]).astype(np.float32)

    fast = fitter(device, side, fix)
    vertices, joints = fast.pose_mano(betas, rotations, wrist)
    assert np.abs(vertices - want_vertices).max() < FLOAT32_NOISE_M
    assert np.abs(joints - want_joints).max() < FLOAT32_NOISE_M
    assert np.abs(fast.fit(betas, rotations, wrist).mano_joints - want_joints).max() < FLOAT32_NOISE_M, "the fit poses with the same phase"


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
    """somafit (``somafit.band``) on GSI rows as dataforge's reader returns them, posed by simplecv for upstream."""
    report = band(device, case)
    assert report.ok, f"{device} out of band on {case!r}: {report.summary()}"
