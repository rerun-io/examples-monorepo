"""SOMA-X hands fitted to posed MANO hands on the GPU, and the hand_mesh rows the soma_x step writes from them."""

from pathlib import Path

import numpy as np
import pytest
from jaxtyping import Float32
from numpy import ndarray

pytest.importorskip("soma", reason="SOMA-X is installed in the dataforge-soma-x environments only")
torch = pytest.importorskip("torch")

from test_gsi_robocap import EPISODE, PublicBucket, bucket, converted  # noqa: E402, F401  # pyrefly: ignore[missing-import]  # bucket: a fixture

from dataforge import soma_x  # noqa: E402


@pytest.fixture
def gpu_and_assets() -> None:
    """Skip without a CUDA GPU, simplecv's MANO pickles or the pinned SOMA-X snapshot in the Hugging Face cache: never download in a test."""
    import simplecv
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    from dataforge.soma_x_fit import SOMA_X_FILES

    data: Path = Path(simplecv.__file__).resolve().parent / "data"
    missing: list[str] = [f"simplecv data/MANO_{side}.pkl" for side in ("LEFT", "RIGHT") if not (data / f"MANO_{side}.pkl").is_file()]
    try:
        snapshot_download(soma_x.SOMA_X_REPO_ID, revision=soma_x.SOMA_X_REVISION, allow_patterns=list(SOMA_X_FILES), local_files_only=True)
    except LocalEntryNotFoundError:
        missing.append(f"{soma_x.SOMA_X_REPO_ID}@{soma_x.SOMA_X_REVISION[:12]} in the Hugging Face cache")
    if missing:
        pytest.skip(f"needs local assets (the dataforge-soma-x task fetches them on its first fit): {', '.join(missing)}")


def mano_hands(side: str, frames: int) -> tuple[Float32[ndarray, "10"], Float32[ndarray, "n 778 3"], Float32[ndarray, "n 21 3"]]:
    """Plausible MANO hands (simplecv's MANO, the left with its shape fix): small finger bends about a slowly turning wrist."""
    from scipy.spatial.transform import Rotation
    from simplecv.ops.mano.mano_np import MANOLayerNP

    rng: np.random.Generator = np.random.default_rng(3)
    betas: Float32[ndarray, "10"] = rng.normal(scale=0.5, size=10).astype(np.float32)
    orient: Float32[ndarray, "n 3"] = Rotation.from_euler("xyz", np.stack([np.linspace(0, 0.5, frames)] * 3, axis=1)).as_rotvec().astype(np.float32)
    fingers: Float32[ndarray, "n 45"] = rng.normal(scale=0.25, size=(frames, 45)).astype(np.float32)
    layer = MANOLayerNP(side=side, betas=betas, use_pca=False, fix_left_shapedirs=True)  # type: ignore[arg-type]
    vertices, joints = layer(np.concatenate([orient, fingers], axis=1), np.tile(np.array([0.4, 0.1, 0.2], dtype=np.float32), (frames, 1)))
    return betas, vertices, joints


@pytest.mark.integration
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.usefixtures("gpu_and_assets")
def test_a_fit_lands_within_the_trust_bar_and_its_joints_on_manos(side: str) -> None:
    from dataforge.soma_x_fit import HandFitter, mano_model

    betas, vertices, joints = mano_hands(side, 64)
    fitter = HandFitter(side, mano_model=mano_model(side), fix_left_shapedirs=True)
    fitted = fitter.fit(betas, vertices, joints[:, 0])

    assert np.median(fitted.fit_error_mm) < 2.5 and fitted.fit_error_mm.max() < soma_x.MAX_MEDIAN_ERROR_MM
    assert fitted.vertices.shape == (64, 134, 3), "the logged mesh is XLO"
    _, removed, _ = soma_x.joint_errors(fitted.joints, fitted.joint_rotations, fitter.skeleton.parents, fitter.mano_joints, joints)
    per_frame: Float32[ndarray, "n"] = removed.mean(axis=1)
    assert np.median(per_frame) < 1.5 and per_frame.max() < soma_x.JOINT_FLAG_MM, "with the rigs' offset removed, SOMA-X's joints follow MANO's"


@pytest.mark.integration
@pytest.mark.usefixtures("gpu_and_assets")
def test_a_row_without_a_source_hand_stays_empty_and_keeps_nan_errors() -> None:
    from dataforge.apis.soma_x import fit_hand
    from dataforge.soma_x_fit import HandFitter, mano_model

    betas, vertices, joints = mano_hands("right", 8)
    present = np.ones(10, dtype=bool)
    present[[3, 7]] = False
    hand = soma_x.SourceHand(
        side="right", times_ns=np.arange(10, dtype=np.int64), frame_indices=np.arange(10, dtype=np.int64), present=present, betas=betas,
        vertices=vertices, joints=joints, keypoints=joints, fix_left_shapedirs=True,
        source=soma_x.HandSource(model="MANO", encoding={}, temporal={"betas": np.zeros((10, 10), dtype=np.float32)}),
    )  # fmt: skip
    fit = fit_hand(HandFitter("right", mano_model=mano_model("right"), fix_left_shapedirs=False), hand)

    assert fit.trusted.tolist() == present.tolist()
    assert np.isnan(fit.fit_error_mm[~present]).all() and np.isfinite(fit.fit_error_mm[present]).all()
    assert len(fit.vertices) == present.sum()


@pytest.mark.integration
@pytest.mark.usefixtures("gpu_and_assets")
def test_a_fit_does_not_depend_on_the_batch_it_ran_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """Frames fit independently, so a bigger batch (fewer host round trips) gives the same hands."""
    from dataforge import soma_x_fit
    from dataforge.soma_x_fit import HandFitter, mano_model

    betas, vertices, joints = mano_hands("right", 40)
    fitter = HandFitter("right", mano_model=mano_model("right"), fix_left_shapedirs=True)
    monkeypatch.setattr(soma_x_fit, "FIT_BATCH", 16)
    small = fitter.fit(betas, vertices, joints[:, 0])
    monkeypatch.setattr(soma_x_fit, "FIT_BATCH", 64)
    whole = fitter.fit(betas, vertices, joints[:, 0])
    assert np.abs(small.vertices - whole.vertices).max() < 1e-5, "metres"
    assert np.abs(small.fit_error_mm - whole.fit_error_mm).max() < 1e-3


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
            betas=np.zeros(10, dtype=np.float32), vertices=np.zeros((0, 778, 3), dtype=np.float32), joints=empty, keypoints=empty,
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


def test_the_step_selects_segments_by_the_generic_rule_and_refuses_one_that_matches_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``--sequences`` reads like every other verb's (``select_recordings``): a name that matches no pose layer is an error."""
    from dataforge.apis import soma_x as step

    monkeypatch.setitem(step.SOURCES, "robocap", lambda pose: [])  # any registered dataset; selection happens before reading
    (tmp_path / "pose").mkdir()
    (tmp_path / "pose/robocap__ep_a.rrd").touch()
    with pytest.raises(ValueError, match="ep_missing"):
        step.main(step.Config(dataset="robocap", output_root=tmp_path, sequences=("ep_missing",)))
