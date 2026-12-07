# somafit

The SOMA-X hand fit of dataforge's `dataforge-soma-x` step as one Mojo source for the GPU and the CPU. It poses MANO from
the source's parameters and does what py-soma-x 0.3.0's `PoseInversion` does with dataforge's settings (upstream
`tools/hand/mano2soma`: the MANO mesh carried to SOMA's topology, the analytical refit, three Lie-algebra Gauss-Newton
steps, the XLO posing), inside an accuracy band of it.

```python
from somafit import HandFitter

fitter = HandFitter("left", mano_model=mano_pkl, soma_assets=soma_dir, fix_left_shapedirs=True, device="gpu")  # or "cpu"
fitted = fitter.fit(betas, rotations, wrist)  # (10,), (n, 16, 3, 3), (n, 3) -> somafit.Fitted
```

## What a reader hands over (`somafit.mano`)

Per hand the betas, the side and `fix_left_shapedirs` (the fitter's); per frame:

- `rotations`, `(n, 16, 3, 3)` float32, row-major, MANO's joint order (wrist, then index, middle, pinky, ring, thumb from
  the knuckle out). Joint 0 is the wrist's world rotation (`global_orient` composed with the frame the source's hands live
  in); joints 1-15 are relative to their parent, in the frame of that side's MANO model.
- `wrist`, `(n, 3)` float32, metres: where MANO's wrist joint lands in the world. MANO's `transl` is not that point: a
  source that ships `transl` hands over `transl + fitter.mano.rest_joints(betas)[0]`.

Rotation matrices, because posing needs them and GSI ships them: its reader only stacks them (world_R_rig ·
`global_orient` at the world wrist, the left hand's fingers mirrored elementwise). A source that ships axis-angle or PCA
coefficients (HO-Cap: `global_orient` + 45 PCA coefficients + `transl`, no shape fix) converts once per hand in numpy as
simplecv does: `MANOLayerNP`'s PCA expansion (the mean pose added), then its `batch_rodrigues`.

The fitter reads the MANO model once from the pickle it is given (`fitter.mano`: template, shape and pose blend shapes,
joint regressor, skinning weights; the joint tree must be MANO's). Per call it shapes MANO and regresses its 16
rest joints with the identity; per frame the device poses MANO as simplecv's `MANOLayerNP` does (pose blend shapes, then
linear blend skinning; within 2.4e-7 m of it, float32 rounding), centres it on its wrist joint and fits SOMA-X to it.
`fitter.pose_mano` returns that posed MANO (778 vertices, 21 joints) for references and tests.

`Fitted` holds the local axis-angle rotations, the root translation, the XLO vertices, the joints, the world joint frames
and `fit_error_mm` per frame, and `mano_joints`: the posed MANO's 21 joints in OpenPose order from the same device pass
(tips: the fitter's `tips` vertices, simplecv's by default), for a source whose joint error needs them. dataforge wraps
the fitter (`dataforge.soma_x_fit.HandFitter`) with its pinned assets and the skeleton the `hand_mesh` layer logs.

- `somafit/mojo/`: the kernels and their runtimes. Every stage is written once for a "team" (`team.mojo`, with the GPU
  reductions): one GPU thread block per frame, or one CPU thread with 16 frames in SIMD lanes (8 on macOS). `phases.mojo`
  holds MANO's posing (`phase_pose_mano`), the skeleton transfer, the refit and the target moments;
  `normal_equations.mojo` the Gauss-Newton normal equations and their GPU and CPU solves; `line_search.mojo` and
  `median_error.mojo` the step and the fit error. `math3d.mojo` holds the lane-generic vector and rotation algebra,
  `hand.mojo` the compiled dimensions and the joint tree, `slots.mojo` the buffer, count and output layouts shared with
  Python. `fit_kernels.mojo` and `identity_kernels.mojo` are the GPU kernels, `gpu_runtime.mojo` runs them (below);
  `identity_cpu.mojo` prepares an identity on the CPU and `fit_cpu.mojo` fits its frames on every core with the GIL
  released.
- `somafit/mano.py`: the MANO model tables and the reader convention.
- `somafit/_static_tables.py`: the identity-independent tables, read once per side from py-soma-x's own layers, in three
  groups, each beside its exporter (`_transfer_tables.py`, `_skin_tables.py`, `_solver_tables.py`), and their check
  against the compiled dimensions.
- `somafit/upstream.py`: py-soma-x's fit as dataforge ran it: the reference of the band and of the benchmark.
- `somafit/band.py`: the accuracy band.

## The GPU runtime

`device="gpu"` is GPU 0 of the accelerator the extension was built for: NVIDIA on Linux, the Apple GPU on a Mac. One Mojo
runtime (`somafit/mojo/gpu_runtime.mojo`) serves both; Python hands it numpy arrays and gets numpy back, with no torch call
on the way. Per fitter it owns:

- the arena: one device buffer with every fixed-size table (`slots.ARENA_SLOTS`: the frame kernels' tables, the identity's
  outputs, the GPU identity's own tables), uploaded once;
- the per-frame buffers, grown to the largest call, and a pinned staging buffer for the frames' MANO parameters;
- its streams and events: the identity on the main stream, each 256-frame chunk uploaded on a copy stream and fitted on one
  of three worker streams (the upload of a chunk overlaps the fit of the ones before it), the packed output copied into a
  pinned block that `fit` returns without a copy (the pool: "Behaviour at the edges").

`fr_gn_kernel` reads its 37 tables from the arena (an Apple GPU binds at most 31 buffers to a kernel) through a table it
takes by value. The targets differ in three measured places, each a `comptime` branch: the identity runs on the CPU on an
Apple GPU (`id_rbf_kernel` needs 69 KB of threadgroup memory, it has 32 KB); an Apple GPU fits a call in one chunk
(unified memory, nothing to overlap; chunks cost it 5 %); the arena table holds device addresses on NVIDIA (offsets cost
the 5090 2.5 %) and offsets on an Apple GPU (a pointer rebuilt from an integer does not read there).

## Build

Hybrid packaging, as slam-rs (AGENTS.md, "Pixi-build packages"). Every workspace environment that uses somafit (`somafit`,
`somafit-dev`, `somafit-mac`, `dataforge-soma-x`, `dataforge-soma-x-dev`) installs it editable, with the Mojo toolchain of
`[feature.somafit]` (Mojo 1.2.0, `max-core` 26.7.0, the pins of `lietorch-mojo`). The `_somafit-build` task compiles the
extension in place (`somafit/_somafit_mojo.so`); every task that imports somafit depends on it, and pixi skips it while
the `.mojo` files are unchanged, so a Python edit rebuilds nothing. The build needs no GPU: the runtime compiles the GPU
kernels for the device it finds, on first use. On a Mac (osx-arm64, `somafit-mac`) the build compiles and links the Metal
kernels: the CPU fitter runs on NEON, and `device="gpu"` runs the identity on the CPU and the frame kernels on the Apple GPU.

`recipe.yaml` (rattler-build) builds the conda package for outside repos (`somafit = { git = ..., subdirectory =
"packages/somafit" }`) and for the `somafit-pkg` environment, which installs it as such a repo would:
`pixi run -e somafit-pkg somafit-pkg-check` imports the installed package and fits once on the CPU. pixi rebuilds that
package when any file in this directory changes. py-soma-x (PyPI only) comes from the consumer environment.

## Tests

`tests/` holds somafit's own tests; upstream py-soma-x is the reference (its `PoseInversion` for the fit, its MANO rig for
the posing). The integration tests need simplecv's MANO pickles in this workspace (or `$SOMAFIT_MANO_DIR`) and the pinned
SOMA-X snapshot in the Hugging Face cache, and skip without them; each runs on the GPU, where the machine has the one the
extension was built for, and on the CPU. dataforge's tests of its fitter (simplecv-posed hands, real GSI rows, the step) stay in
`packages/dataforge/tests/test_soma_x_fit.py`.

```bash
pixi run -e somafit-dev --frozen gate                 # lint, typecheck, deadcode, unit and integration tests (Linux, NVIDIA)
pixi run -e somafit-mac --frozen tests-integration    # on a Mac: the CPU and the Apple GPU, upstream on the CPU torch
SOMAFIT_POSE_DIR=<output_root>/pose pixi run -e dataforge-soma-x-dev --frozen tests-integration   # real GSI rows
```

## Speed

`pixi run -e dataforge-soma-x --frozen dataforge-soma-x-bench --pose-dir <output_root>/pose`: RTX 5090 and Ryzen 9 9950X3D, the 200 hands
(162,240 hand-frames) of the 100-episode GSI smoke set, median of 5 runs in a window with the 5090 to itself (its lock
held, the other GPU work frozen). somafit's time includes posing MANO from the parameters; upstream is handed the posed
vertices (`pose_mano`, untimed):

| | median | vs upstream | band (200 hands) |
|---|---|---|---|
| upstream (py-soma-x on CUDA) | 26.60 s | 1x | reference |
| `device="gpu"` | 0.39 s | 68x | 200/200; vertex p99 0.016 mm, rotation p99 0.013 deg |
| `device="cpu"` | 0.82 s | 32x | 200/200; vertex p99 0.016 mm, rotation p99 0.042 deg |

The upstream row is from an earlier run. In the same window, interleaved with two earlier builds: the runtime before its
review fixes 0.391 s and 0.809 s, the torch-driven CUDA path 0.396 s and 0.813 s (the whole `dataforge-soma-x` step over the
100 episodes: 7.4-7.9 s on the GPU and 7.2-7.7 s on the CPU for all three; start-up dominates it).

On a Mac mini (M4, `somafit-mac`), the same 200 hands against stored upstream fits, interleaved with the earlier Metal path:
`device="cpu"` (8 NEON lanes) 5.96-5.99 s (before the review fixes 5.87-5.93 s), `device="gpu"` 6.58 s (6.58-6.61 s; the
Metal path 6.74 s), both 200/200 (rotation p99 0.045 and 0.040 deg).

Taking parameters instead of vertices cut the GPU fit from 0.44 s to 0.41 s although it now poses MANO too: a frame
crosses to the device as 147 floats instead of 2,337, and the input check reads 16 times less (7 ms per 162,240 frames; on
vertices it took the GPU fit from 0.385 to 0.44 s).

## Accuracy band

Per frame, against `somafit.upstream` on the same input in the same process (`somafit.band.compare`):

- `fit_error_mm <= upstream * 1.01 + 0.01 mm` (a lower error is allowed); the same for the joint error
  (`HandFitter.joint_error_mm`: `somafit.mano.joint_errors`, offset removed, mean over MANO's 21 joints), which
  dataforge's `hand_mesh` layer writes too; `somafit.band.check` computes both for a fitter. Each joint's offset comes
  from the frames where that joint is finite in the source and the fit; a frame that misses one is unscored (NaN);
- XLO vertices and joints: p99 distance to upstream's, over the frames and points of one fit call, <= 0.1 mm;
- the trust bar: a frame upstream trusts (`fit_error <= 3 mm`) stays trusted.

Two rules are ours, not the decided band:

- **`TRUST_NOISE_MM` = 0.002 mm (deliberate, to be confirmed).** A frame counts as flipped only when somafit moved its
  error by more than 2 um. Upstream's own `fit_error` moves by up to 0.7 um between two instances (atomic sums in its
  kernels), and the fast fits by up to 1.4 um on 60 real noisy 1,025-frame cases. A frame that upstream puts within that
  distance of 3 mm lands on either side of the bar by rounding alone, upstream against itself too, so the literal rule made
  the band test flaky.
- **Guards on the fields the decided rules never read:** root translation p99 <= 0.1 mm, and the p99 angle to upstream's
  local rotations (`Fitted.rotations`, all 25 joints) and world joint frames (`Fitted.joint_rotations`) <= 1 deg. They catch
  a world-instead-of-local rotation, an axis-angle sign error or a wrong root.

`tests/test_band.py` checks every device with hypothesis (12 examples per strategy, `deadline=None`): synthetic MANO hands
(betas in [-3, 3], a random orientation per frame, PCA finger poses up to 2.5 sigma on the first 12 components and 1 sigma
on the rest, wrists within 1 m, both sides, both shape fixes, batches of 1, 7, 64 and 1,025 frames); somafit gets the parameters,
upstream the same hands posed by py-soma-x's MANO rig. dataforge's `test_soma_x_fit.py` adds real GSI rows with every joint
rotation turned by up to 0.03 rad of noise (`SOMAFIT_POSE_DIR=<output_root>/pose`; unset skips them), posed by simplecv for
upstream. `tests/test_mano.py` holds the device's MANO to py-soma-x's within 1e-6 m (dataforge's `test_soma_x_fit.py` holds
it to simplecv's) (24 examples per device: both sides, both shape fixes, full-pose and PCA inputs, betas in
[-3, 3], up to 300 frames), through `pose_mano` and through `Fitted.mano_joints`.

**Known limit.** Beyond the anatomical range (PCA finger amplitude 1.5 to 2.5 times the strategies' limits), single frames
can land on another solution than upstream's: we measured up to 0.36 mm and 1.8 deg on 1 to 2 frames in 8,200 per amplitude,
and an earlier review of the parallel CUDA and Rust ports up to 0.8 mm and 5 deg. The per-call p99 and the 1 % term let such
frames pass (`tests/test_band.py`). None occur at amplitude <= 1 or in
the GSI hands (largest per-frame vertex difference in the hand_mesh layers of the 100 smoke-set episodes: 0.04 mm).

## Behaviour at the edges

- `fit` raises `ValueError` for an empty batch, for betas that are not 10 finite numbers, and for rotations or wrists of
  other shapes. A frame with a non-finite rotation or wrist comes back all NaN, as upstream's does, and leaves the other
  frames alone. The kernels themselves do not carry NaN reliably (such a frame came back from the GPU as 0 mm, inf or NaN
  from run to run), so `fit` marks these frames from its input. The check stays on the host: it costs 7 ms per 162,240
  frames, and marking frames on the device would take a flag through all five kernels.
- A GPU fit that fails part way drains the runtime's streams before raising, so the next call runs normally; if they cannot
  be drained, the fitter refuses every later call.
- Threads: `fit` (and `pose_mano`) holds the fitter's lock, because every call reuses the fitter's buffers, identity and, on the GPU, its
  streams. Two threads that share one fitter run one after the other and get the serial results; without the lock they got
  vertices wrong by up to 38 mm on the GPU and 12 mm on the CPU, with no error. Every fitter has its own CPU runtime (the
  scratch buffers its GIL-free calls write), so one fitter per thread runs in parallel.
- Memory: on the GPU, the arrays of a `Fitted` are views of one pinned host block per call, from a pool in
  `somafit.fitter` (a block is rounded up to an eighth of a power of two); the block goes back to the pool when the last
  array of the result is gone. Holding the fits of all 200 smoke-set hands pins about 0.6 GB; once released, the pool keeps
  at most `IDLE_PINNED_BYTES` (1 GiB) of them idle and frees the oldest past that. The Mojo runtime grows its pinned memory in
  large steps: the first time the results held at once pass about 1.2 GB, one `fit` pauses for about 0.4 s (the benchmark's
  second run, which allocates while the first run's fits are still held). Copying every result to pageable memory inside
  `fit` cost 40 ms of the 0.44 s, so `fit` does not; callers that keep results for long copy them (`np.array`). dataforge's
  step copies them into its own arrays per hand. The device frame buffers grow to the largest batch seen and stay
  allocated.
- The GPU is not bitwise repeatable from call to call (shared-memory atomics; neither is upstream). The CPU is, and its SIMD
  lanes (16, or 8 on macOS) match a single lane to f32 rounding.
- `device` is `gpu` or `cpu`. `gpu` is GPU 0 of the build's accelerator; on a machine without one, `HandFitter` raises
  `RuntimeError` (`somafit.gpu_available()` asks first: in Mojo 1.2.0 a `DeviceContext()` with no visible GPU segfaults).
