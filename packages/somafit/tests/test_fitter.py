"""What the fitter does with batches, layouts, threads and bad input, on the GPU and on the CPU."""

import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from helpers import DEVICES, fitter, needs, synthetic_case

from somafit import Device


@pytest.mark.integration
@pytest.mark.usefixtures("assets")
@pytest.mark.parametrize("device", DEVICES)
def test_a_fit_does_not_depend_on_its_batch(device: Device) -> None:
    needs(device)
    case = synthetic_case("right", True, 1057, seed=42, amplitude=0.5)
    fast = fitter(device, "right", True)
    whole = fast.fit(case.betas, case.rotations, case.wrist)
    part = fast.fit(case.betas, case.rotations[:35], case.wrist[:35])
    one = fast.fit(case.betas, case.rotations[500:501], case.wrist[500:501])
    metres: float = 1e-6 if device == "cpu" else 5e-5
    assert np.abs(part.vertices - whole.vertices[:35]).max() < metres
    assert np.abs(one.vertices[0] - whole.vertices[500]).max() < metres
    assert abs(float(one.fit_error_mm[0]) - float(whole.fit_error_mm[500])) < (1e-5 if device == "cpu" else 0.01)
    assert np.abs(whole.mano_joints - case.keypoints).max() < 1e-6, "the posed MANO's joints are simplecv's"


@pytest.mark.integration
@pytest.mark.usefixtures("assets")
@pytest.mark.parametrize("frames", [1, 7, 16, 17, 35])
def test_cpu_simd_lanes_match_one_lane_and_do_not_see_each_other(frames: int) -> None:
    case = synthetic_case("right", True, frames, seed=100 + frames, amplitude=0.4)
    cpu = fitter("cpu", "right", True)
    order = np.random.default_rng(frames).permutation(frames)
    default: int = cpu._cpu_lanes
    try:
        fits = {}
        for lanes in (16, 8, 1):
            cpu._cpu_lanes = lanes
            fits[lanes] = cpu.fit(case.betas, case.rotations, case.wrist)
        cpu._cpu_lanes = 16
        shuffled = cpu.fit(case.betas, case.rotations[order], case.wrist[order])
    finally:
        cpu._cpu_lanes = default
    lanes16 = fits[16]
    assert np.array_equal(shuffled.fit_error_mm, lanes16.fit_error_mm[order]) and np.array_equal(shuffled.vertices, lanes16.vertices[order])
    for lanes in (16, 8):
        assert np.abs(fits[lanes].fit_error_mm - fits[1].fit_error_mm).max() < 1e-3
        assert np.linalg.norm(fits[lanes].vertices - fits[1].vertices, axis=-1).max() < 1e-5, "metres: f32 FMA rounding only"


@pytest.mark.integration
@pytest.mark.usefixtures("assets")
@pytest.mark.parametrize("device", DEVICES)
def test_threads_sharing_one_fitter_get_the_serial_results(device: Device) -> None:
    """``fit`` holds the fitter's lock: without it, two threads on one GPU fitter got vertices wrong by metres, silently."""
    needs(device)
    cases = [synthetic_case("left", True, 300 + 50 * index, seed=index) for index in range(6)]
    fast = fitter(device, "left", True)
    serial = [fast.fit(case.betas, case.rotations, case.wrist).vertices for case in cases]
    threaded: list[np.ndarray | None] = [None] * len(cases)
    errors: list[BaseException] = []

    def work(indices: range) -> None:
        try:
            for _ in range(2):
                for index in indices:
                    threaded[index] = fast.fit(cases[index].betas, cases[index].rotations, cases[index].wrist).vertices
        except BaseException as error:  # re-raised on the main thread below
            errors.append(error)

    threads = [threading.Thread(target=work, args=(range(start, len(cases), 2),)) for start in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors, errors
    worst = [float(np.abs(got - want).max()) if got is not None else np.inf for got, want in zip(threaded, serial, strict=True)]
    assert max(worst) < 1e-4, f"largest vertex difference per hand from the serial fit, m: {worst}"


@pytest.mark.integration
@pytest.mark.usefixtures("assets")
@pytest.mark.parametrize("device", DEVICES)
def test_bad_input_raises_and_a_non_finite_frame_stays_in_its_frame(device: Device) -> None:
    needs(device)
    fast = fitter(device, "right", True)
    case = synthetic_case("right", True, 8, seed=5, amplitude=0.5)
    with pytest.raises(ValueError, match="n > 0"):
        fast.fit(case.betas, case.rotations[:0], case.wrist[:0])
    with pytest.raises(ValueError, match="finite"):
        fast.fit(np.full(10, np.nan, dtype=np.float32), case.rotations, case.wrist)
    with pytest.raises(ValueError, match="10 finite"):
        fast.fit(np.zeros(16, dtype=np.float32), case.rotations, case.wrist)
    # Under pytest the jaxtyping hints reject wrong shapes first (beartype); outside it, fit's own check does.
    wrong_shape = (ValueError, sys.modules["beartype.roar"].BeartypeException)
    with pytest.raises(wrong_shape):
        fast.fit(case.betas, case.rotations[:, :15], case.wrist)
    with pytest.raises(wrong_shape):
        fast.fit(case.betas, case.rotations, case.wrist[:4])
    clean = fast.fit(case.betas, case.rotations, case.wrist)
    others = np.arange(8) != 3
    for poison in ("rotation", "wrist"):
        rotations, wrist = case.rotations.copy(), case.wrist.copy()
        if poison == "rotation":
            rotations[3, 7, 1, 2] = np.nan
        else:
            wrist[3, 0] = np.inf
        for _ in range(3):  # the GPU's result for such a frame had varied from call to call
            dirty = fast.fit(case.betas, rotations, wrist)
            assert np.isnan(dirty.fit_error_mm[3]) and np.isnan(dirty.vertices[3]).all() and np.isnan(dirty.rotations[3]).all()
            assert dirty.mano_joints is not None and np.isnan(dirty.mano_joints[3]).all()
            assert np.abs(dirty.vertices[others] - clean.vertices[others]).max() < 5e-5


def test_old_device_names_are_refused_before_any_work() -> None:
    from somafit import HandFitter

    # Under pytest the Literal hint rejects them first (beartype); outside it, the fitter's own check does.
    refused = (ValueError, sys.modules["beartype.roar"].BeartypeException)
    for name in ("cuda", "cuda:0", "mps"):
        with pytest.raises(refused):
            HandFitter("right", mano_model=Path("unused.pkl"), soma_assets=Path("unused"), fix_left_shapedirs=False, device=name)  # pyrefly: ignore[bad-argument-type]


@pytest.mark.skipif(sys.platform == "darwin", reason="a Mac cannot hide its Apple GPU from one process")
def test_a_process_that_sees_no_gpu_says_so_instead_of_crashing() -> None:
    """``DeviceContext()`` segfaults in Mojo 1.2.0 when no GPU is visible: ``gpu_available`` and the runtime ask first."""
    probe: str = (
        "import somafit\nfrom somafit import _somafit_mojo\nprint('available', somafit.gpu_available())\n"
        "try:\n    _somafit_mojo.create_gpu_runtime((), (), {})\nexcept Exception as error:\n    print('raised', error)\n"
    )
    done = subprocess.run([sys.executable, "-c", probe], env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "available False" in done.stdout and "raised" in done.stdout and "sees none" in done.stdout, done.stdout


@pytest.mark.integration
@pytest.mark.usefixtures("assets")
def test_gpu_results_keep_their_values_while_later_fits_reuse_pinned_memory() -> None:
    """The GPU's output lands in pooled pinned blocks that ``fit`` returns without a copy: a block goes back to the pool only
    when every array of its fit is gone, so a kept result never changes under later fits."""
    needs("gpu")
    from somafit import fitter as fitter_module

    fast = fitter("gpu", "right", True)
    first_case = synthetic_case("right", True, 300, seed=11, amplitude=0.5)
    kept = fast.fit(first_case.betas, first_case.rotations, first_case.wrist)
    snapshot = kept.vertices.copy()
    for seed in range(4):
        case = synthetic_case("right", True, 300, seed=20 + seed, amplitude=0.5)
        fast.fit(case.betas, case.rotations, case.wrist)
    assert np.array_equal(kept.vertices, snapshot)
    free: int = len(fitter_module._FREE_BLOCKS)
    del kept
    assert len(fitter_module._FREE_BLOCKS) == free + 1, "the last array of a fit returns its block"


@pytest.mark.integration
@pytest.mark.usefixtures("assets")
def test_a_gpu_fit_that_fails_part_way_drains_its_work_or_leaves_the_fitter_refusing_calls() -> None:
    """A fit that fails after it queued work used to return while copies and kernels still ran; the next call could then
    overwrite their buffers. Now the runtime drains its streams before raising and the next fit is clean; when even the
    drain fails, the fitter refuses every later call (and lends out no pinned block) instead of reusing those buffers."""
    needs("gpu")
    from assets import mano_model, soma_assets

    from somafit import HandFitter, _somafit_mojo
    from somafit import fitter as fitter_module

    fast = HandFitter("right", mano_model=mano_model("right"), soma_assets=soma_assets(), fix_left_shapedirs=True, device="gpu")  # broken below
    case = synthetic_case("right", True, 600, seed=8, amplitude=0.5)  # three chunks on NVIDIA, one on an Apple GPU
    clean = fast.fit(case.betas, case.rotations, case.wrist)

    _somafit_mojo.inject_gpu_fault(fast._runtime, 0, False)
    with pytest.raises(Exception, match="injected submission fault after chunk 0"):
        fast.fit(case.betas, case.rotations, case.wrist)
    assert _somafit_mojo.gpu_runtime_usable(fast._runtime) and not fitter_module._QUARANTINED
    again = fast.fit(case.betas, case.rotations, case.wrist)
    assert np.abs(again.vertices - clean.vertices).max() < 5e-5 and np.abs(again.fit_error_mm - clean.fit_error_mm).max() < 0.01

    _somafit_mojo.inject_gpu_fault(fast._runtime, 0, True)
    with pytest.raises(Exception, match="injected submission fault"):
        fast.fit(case.betas, case.rotations, case.wrist)
    assert not _somafit_mojo.gpu_runtime_usable(fast._runtime) and len(fitter_module._QUARANTINED) == 1
    with pytest.raises(Exception, match="unusable.*injected drain fault"):
        fast.fit(case.betas, case.rotations, case.wrist)
    with pytest.raises(Exception, match="unusable"):
        fast.pose_mano(case.betas, case.rotations, case.wrist)
    with pytest.raises(Exception, match="unusable"):
        _somafit_mojo.pinned_block(fast._runtime, 16)


@pytest.mark.integration
@pytest.mark.usefixtures("assets")
def test_the_idle_pinned_pool_stays_within_its_budget_and_a_retained_slice_keeps_its_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """Results of growing sizes used to leave every smaller block pinned for the life of the process. The pool now frees
    the oldest idle blocks past its byte budget, and at once a block larger than the budget; a slice that outlives its
    fit still owns its block, which no later fit reuses."""
    needs("gpu")
    from somafit import fitter as fitter_module

    fast = fitter("gpu", "right", True)
    width: int = fast._out_width * 4  # bytes per frame
    budget: int = 1000 * width
    monkeypatch.setattr(fitter_module, "IDLE_PINNED_BYTES", budget)
    with fitter_module._BLOCKS_LOCK:
        fitter_module._FREE_BLOCKS.clear()

    first = synthetic_case("right", True, 40, seed=30, amplitude=0.5)
    kept = fast.fit(first.betas, first.rotations, first.wrist).vertices[3:5]  # a slice: the fit's other arrays are gone
    snapshot = kept.copy()
    for frames in (100, 200, 400, 800, 1600):  # 1,600 frames: a block larger than the whole budget
        case = synthetic_case("right", True, frames, seed=frames, amplitude=0.5)
        result = fast.fit(case.betas, case.rotations, case.wrist)
        del result
        assert fitter_module._idle_pinned_bytes() <= budget, f"after {frames} frames"
        assert np.array_equal(kept, snapshot), f"the retained slice changed after a fit of {frames} frames"
    capacities: list[int] = [capacity for capacity, _ in fitter_module._FREE_BLOCKS]
    assert capacities and max(capacities) * 4 < budget, "the 1,600-frame block was freed, the smaller ones kept"
    del kept
    assert fitter_module._idle_pinned_bytes() <= budget and len(fitter_module._FREE_BLOCKS) == len(capacities) + 1
