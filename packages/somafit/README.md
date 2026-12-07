# somafit

The SOMA-X hand fit of dataforge's `dataforge-soma-x` step as one Mojo source for the GPU (NVIDIA CUDA and Apple Silicon
Metal) and the CPU (AVX-512 / NEON). It loads precomputed SOMA-X static tables from a `.safetensors` file, reads the
MANO pickle directly, poses MANO from the source's parameters on the device, and runs py-soma-x 0.3.0's `PoseInversion`
with dataforge's settings (upstream `tools/hand/mano2soma`: the MANO mesh carried to SOMA's topology, the analytical
refit, three Lie-algebra Gauss-Newton steps, the XLO posing), inside an accuracy band of it — with **no `torch`,
`py-soma-x`, `warp`, or `usd-core` in the runtime environment**.

```python
from somafit import HandFitter, load_tables

tables = load_tables(tables_path, "left")  # ~1 ms mmap + pyserde validation
fitter = HandFitter(tables, mano_model=mano_pkl, fix_left_shapedirs=True, device="gpu")  # or "cpu"
fitted = fitter.fit(betas, rotations, wrist)  # (10,), (n, 16, 3, 3), (n, 3) -> somafit.Fitted
joint_err_mm = fitter.joint_error_mm(fitted, keypoints)
```

## What a reader hands over (`somafit.mano`)

Per hand the betas, the side (carried by `tables.side`) and `fix_left_shapedirs`; per frame:

- `rotations`, `(n, 16, 3, 3)` float32, row-major, MANO's joint order (wrist, then index, middle, pinky, ring, thumb from
  the knuckle out). Joint 0 is the wrist's world rotation (`global_orient` composed with the frame the source's hands live
  in); joints 1-15 are relative to their parent, in the frame of that side's MANO model.
- `wrist`, `(n, 3)` float32, metres: where MANO's wrist joint lands in the world. MANO's `transl` is not that point: a
  source that ships `transl` hands over `transl + fitter.mano.rest_joints(betas)[0]`.

Rotation matrices, because posing needs them and GSI ships them: its reader only stacks them (`world_R_rig ·
global_orient` at the world wrist, the left hand's fingers mirrored elementwise). A source that ships axis-angle or PCA
coefficients (HO-Cap: `global_orient` + 45 PCA coefficients + `transl`, no shape fix) converts once per hand in numpy as
simplecv does: `MANOLayerNP`'s PCA expansion (the mean pose added), then its `batch_rodrigues`.

The fitter reads the MANO model once directly from the pickle it is given (`fitter.mano`: template, shape and pose blend
shapes, joint regressor, skinning weights; the joint tree must be MANO's). Per call it shapes MANO and regresses its 16
rest joints with the identity; per frame the device poses MANO as simplecv's `MANOLayerNP` does (within 2.4e-7 m of it,
float32 rounding), centres it on its wrist joint and fits SOMA-X to it.

`Fitted` holds the local axis-angle rotations, the root translation, the XLO vertices, the joints, the world joint frames,
`fit_error_mm` per frame, and `mano_joints` (the posed MANO's 21 joints in OpenPose order from the same device pass).
`HandFitter` also exposes `.faces`, `.parents`, `.joint_names`, and `.joint_error_mm(fitted, keypoints)`.

## Module layout

- `somafit/mojo/`: the kernels and their runtimes (7 files). Every stage is written once for a "team" (`team.mojo`):
  one GPU thread block per frame, or one CPU thread with 16 frames in SIMD lanes (8 on macOS). `phases.mojo` holds all 8
  single-source phases (MANO posing, skeleton transfer, analytical refit, root update, target moments, Gauss-Newton normal
  equations, children-first sparse 3x3 Cholesky with fused forward solve, 5-way line search, and median error);
  `math3d.mojo` holds the compiled dimensions, joint tree, lane-generic 3D algebra, rotations and polar SVD; `slots.mojo`
  holds the unified `TableSet` and arena/output layouts; `identity.mojo` prepares an identity on the CPU (shaping,
  template repose, moments and 25 parallel RBF solves) for every backend; `drivers.mojo` holds the GPU kernels and CPU
  parallel driver; `_somafit_mojo.mojo` holds the unified GPU runtime, CPU runtime and CPython bindings.
- `somafit/tables.py`: `@serde` `HandTables` schema, `CompiledDims`, `check_tables` / `check_mano`, CSR chunk schedule
  builder, and `load_tables(path, side)`.
- `somafit/mano.py`: pure-pickle `ManoModel.load`, `rest_joints`, and `joint_errors`.
- `somafit/fitter.py`: `HandFitter`, `Fitted`, `gpu_available`, and the pinned host memory pool.
- `tools/export_tables.py`: dev-only one-off exporter from `nvidia/SOMA-X` (via `py-soma-x` + `torch`) to
  `somafit_tables.safetensors`.
- `tests/band.py` & `tests/upstream.py`: the accuracy band and the upstream `py-soma-x` oracle (fit and MANO posing),
  outside the runtime package; dataforge's bench and tests import them from here (editable install).

## Precomputed tables (`somafit_tables.safetensors`)

The identity-independent SOMA-X tables for both `left` and `right` hands live in a single **4.32 MB** `.safetensors` file
(SOMA-only; MANO pickles stay separate per caller for MPI-IS licensing and per-dataset `fix_left_shapedirs`).

- **Location & versioning:** hosted in the private Hugging Face model repo **`pablovela5620/somafit-tables`** as
  `somafit_tables.safetensors`, pinned by commit SHA (`somafit.tables.TABLES_REPO_ID` / `TABLES_REVISION`, which every
  caller imports). Callers (`dataforge.soma_x_fit.soma_tables()`, `tests/assets.py`) fetch it once via
  `huggingface_hub.hf_hub_download(..., local_files_only=True)` (zero network calls once cached; `$SOMAFIT_TABLES` overrides
  for local testing).
- **Door validation:** the safetensors JSON metadata header stores `layout_version`, `soma_revision`, `soma_asset_hash`
  (SHA-256 of the 8 pinned `nvidia/SOMA-X` hand files), `dims`, and `joint_names_{left,right}`. `load_tables(path, side)`
  verifies the header against `LAYOUT_VERSION`, `EXPECTED_SOMA_ASSET_HASH`, and `CompiledDims.native()`, validates every
  tensor's dtype and shape into `@serde(deny_unknown_fields=True) HandTables`, and runs `check_tables` in `__post_init__`.
- **Regenerating on an upstream bump:** run the dev-only exporter once in `somafit-dev` (where `torch` and `py-soma-x`
  stay installed for exporting and upstream oracle tests), upload to `pablovela5620/somafit-tables`, and bump
  `EXPECTED_SOMA_ASSET_HASH` / `TABLES_REVISION`:
  ```bash
  pixi run -e somafit-dev --frozen python tools/export_tables.py \
      --soma-assets <soma_x_snapshot_dir> --mano-dir <mano_pkl_dir> --output somafit_tables.safetensors
  ```

### Tables stored in `HandTables` (76 canonical arrays per side)

The 28 GPU CSR chunk-schedule arrays (`*_c_seg`, `*_c_start`, `*_c_len`, `blkc_*`, `rc_*`, `lvl_chunk_off`) and 14 table
counts are derived deterministically in `HandTables.runtime_buffers()` at load (~0.05 ms) rather than stored on disk.

| Group | Table fields | Dtype & shape | Derived from / read by |
|---|---|---|---|
| **Topology & template rig** | `faces`, `parents`, `tmpl_bind`, `tmpl_local` | `u32[f,3]`, `i64[25]`, `f32[25,12]` ×2 | `SOMAHandLayer(xlo)` & `fit_layer.skeleton_transfer`; exposed on `HandFitter` & read by CPU identity |
| **Barycentric transfers** | `mano_tri`, `mano_bary`, `xlo_tri`, `xlo_bary` | `i32[v,3]`, `f32[v,4]`, `i32[x,3]`, `f32[x,4]` | `_to_soma_interp` & `identity_lod_transfer` (permuted by skinning bone order); CPU identity & phase 0 |
| **Mid dense & top-8 skinning** | `dn`, `di`, `dw`, `l8n`, `l8i`, `l8w` | `i32[v]`, `i32[10,v]`, `f32[10,v]`, `i32[v]`, `i32[8,v]`, `f32[8,v]` | Compacted nonzeros of `fit_layer.skinning_weights` & `batched_skinning` (slot-major); phases 4, 6, 7 |
| **Error mask & XLO skinning** | `kept_vids`, `x_lbs_n`, `x_lbs_idx`, `x_lbs_w` | `i32[vk]`, `i32[x]`, `i32[x,8]`, `f32[x,8]` | `excluded_vert_ids` & `xlo.batched_skinning`; phase 7 median error & final XLO LBS |
| **Mid template repose CSR** | `m_reg_off`, `m_reg_col`, `m_reg_val`, `m_rs_joint`, `m_rs_seg_off`, `m_rs_vid`, `m_rs_centered` | `i32[26]`, `i32[nnz]`, `f32[nnz]`, `i32[nk]`, `i32[nk+1]`, `i32[nnz]`, `f32[nnz,3]` | `fit_layer.skeleton_transfer` joint regressors & stage-1 rotation skinning; CPU identity |
| **XLO template repose CSR** | `x_reg_off`, `x_reg_col`, `x_reg_val`, `x_rs_joint`, `x_rs_seg_off`, `x_rs_vid`, `x_rs_centered` | `i32[26]`, `i32[nnz]`, `f32[nnz]`, `i32[nk]`, `i32[nk+1]`, `i32[nnz]`, `f32[nnz,3]` | `xlo.skeleton_transfer` mapped through `mid_to_low`; CPU identity |
| **Pose-inversion transfer CSR** | `rbf_off`, `rbf_col`, `rs_joint`, `rs_seg_off`, `rs_vid` | `i32[26]`, `i32[nnz]`, `i32[nk]`, `i32[nk+1]`, `i32[nnz]` | `inv._skel_transfer.regressor_mask` & stage-1 skinning; CPU identity RBF solve & phase 1 |
| **5-level analytical refit** | `lvl_joint_off`, `lvl_joints`, `lvl_jrow_off`, `row_vid`, `row_subw`, `row_subi`, `row_nonw`, `row_noni`, `row_sw` | `i32[6]`, `i32[lj]`, `i32[lj+1]`, `i32[nr]`, `f32/i32[5,nr]` ×2, `f32[nr]` | `PoseInversion._cache['all_level_data']` (sorted per joint after first 2 rows, slot-major); phase 2 refit |
| **Target moments & bone pairs** | `bw_off`, `bw_v`, `bw_w`, `pair_a`, `pair_b`, `pair_off`, `pair_v`, `pair_w`, `r5_off`, `r5_v`, `r5_w` | `i32`/`f32` CSRs (`26` / `npairs`) | Co-occurring skinning bone pairs & root-joint `joint_cache[0]`; CPU identity & phases 3–4 |
| **GN blocks & subtrees** | `binc_off`, `binc_pair`, `binc_role`, `blk_j`, `blk_k`, `blk_s`, `blk_off`, `blk_pair`, `blk_orient`, `sub_off`, `sub_list` | `i32` / `f32` CSRs (`325` upper blocks, `25` subtrees) | Ancestor-chain bone-pair incidences & subtree weight inner products; phase 4 GN build |
| **Sparse 3×3 block Cholesky** | `chol_diag_slot`, `chol_col_off`, `chol_col_rows`, `chol_col_slots`, `chol_pair_off`, `chol_pair_a`, `chol_pair_b`, `blk_to_chol_slot` | `i32[25]`, `i32[26]`, `i32[cnz]` ×2, `i32[cb+1]`, `i32[cp]` ×2, `i32[325]` | Symbolic children-first (`p = 24 - j`) block elimination of `blk_off` (139 lower blocks); phase 4/5 GN solve |

## The GPU runtime

`device="gpu"` is GPU 0 of the accelerator the extension was built for: NVIDIA on Linux, the Apple GPU on a Mac. One Mojo
runtime (`somafit/mojo/_somafit_mojo.mojo`) serves both; Python hands it numpy arrays and gets numpy back, with no torch
call on the way. Per fitter it owns:

- the arena: one device buffer with every fixed-size table (`slots.ARENA_SLOTS`: the 12 identity outputs as a contiguous
  prefix, followed by the 67 frame static tables), uploaded once;
- the per-frame buffers, grown to the largest call, a pinned staging buffer for the frames' MANO parameters, and a small
  (~72 KB) pinned identity staging buffer;
- its streams and events: the inputs (`rotations`, `wrist`) upload on a copy stream while the CPU prepares the identity
  and stages its 12 outputs into one contiguous pinned H2D copy; on NVIDIA, 256-frame chunks run across three worker
  streams (on an Apple GPU, all frames run in one chunk); the packed output copies into a pinned block that `fit` returns
  without a copy (the pool: "Behaviour at the edges").

`fr_gn_kernel` reads its tables from the arena (an Apple GPU binds at most 31 buffers to a kernel) through a `TableSet`
it takes by value (`ArenaTable` holds device addresses on NVIDIA and float offsets into `arena` on an Apple GPU).
Static threadgroup memory stays under Metal's 32 KB cap (~25.3 KB in `fr_gn_kernel`).

## Build

Hybrid packaging, as slam-rs (AGENTS.md, "Pixi-build packages"). Every workspace environment that uses somafit (`somafit`,
`somafit-dev`, `somafit-mac`, `dataforge-soma-x`, `dataforge-soma-x-dev`) installs it editable, with the Mojo toolchain of
`[feature.somafit]` (Mojo 1.2.0, `max-core` 26.7.0, the pins of `lietorch-mojo`). The `_somafit-build` task compiles the
extension in place (`somafit/_somafit_mojo.so`); every task that imports somafit depends on it, and pixi skips it while
the `.mojo` files are unchanged, so a Python edit rebuilds nothing.

The production `somafit` and `somafit-pkg` environments contain **no `torch`, `py-soma-x`, `warp`, or `usd-core`** — only
`numpy`, `scipy`, `jaxtyping`, `safetensors`, `pyserde`, `orjson`, `tomli-w`, and the Mojo runtime. `somafit-dev` and
`somafit-mac` add `torch` and `py-soma-x` solely for running the upstream oracle tests and `tools/export_tables.py`.

`recipe.yaml` (rattler-build) builds the standalone conda package for outside repos and for `somafit-pkg`:
`pixi run -e somafit-pkg --frozen somafit-pkg-check` imports the installed package, loads the precomputed safetensors
tables, fits once on the CPU, and asserts that `torch`, `soma`, `warp`, and `pxr` are not imported.

## Tests

`tests/` holds somafit's own tests; `tests/upstream.py` and `tests/band.py` carry the upstream `py-soma-x` reference and
accuracy band. The integration tests need simplecv's MANO pickles (`$SOMAFIT_MANO_DIR`), the precomputed safetensors
tables (`$SOMAFIT_TABLES` or HF cache), and the pinned SOMA-X snapshot (for the upstream oracle), and skip without them.
dataforge's tests stay in `packages/dataforge/tests/test_soma_x_fit.py`.

```bash
pixi run -e somafit-dev --frozen gate                 # lint, typecheck, deadcode, unit and integration tests (Linux, NVIDIA)
pixi run -e somafit-mac --frozen tests-integration    # on a Mac: the CPU and the Apple GPU, upstream on the CPU torch
pixi run -e somafit-pkg --frozen somafit-pkg-check    # standalone conda package, zero torch / py-soma-x
SOMAFIT_POSE_DIR=<output_root>/pose pixi run -e dataforge-soma-x-dev --frozen tests-integration   # real GSI rows
```

## Accuracy band

Per frame, against `UpstreamFitter` on the same input in the same process (`tests/band.py`, `dataforge/apis/soma_x_bench.py`):

- `fit_error_mm <= upstream * 1.01 + 0.01 mm` (a lower error is allowed); the same for the joint error
  (`HandFitter.joint_error_mm`: `somafit.mano.joint_errors`, offset removed, mean over MANO's 21 joints);
- XLO vertices and joints: p99 distance to upstream's, over the frames and points of one fit call, <= 0.1 mm;
- root translation p99 <= 0.1 mm; local rotations (`Fitted.rotations`) and world joint frames (`Fitted.joint_rotations`)
  p99 angle <= 1 deg;
- the trust bar: a frame upstream trusts (`fit_error <= 3 mm`) stays trusted (with `TRUST_NOISE_MM = 0.002 mm` noise
  margin).

**Known limit.** Beyond the anatomical range (PCA finger amplitude 1.5 to 2.5 times the strategies' limits), single frames
can land on another solution than upstream's (up to 0.36–0.8 mm and 1.8–5 deg on 1–2 frames in 8,200), which the per-call
p99 and 1% term let through (`tests/test_band.py`). None occur at amplitude <= 1 or in the GSI hands.

## Behaviour at the edges

- `fit` raises `ValueError` for an empty batch, for betas that are not 10 finite numbers, and for rotations or wrists of
  other shapes. A frame with a non-finite rotation or wrist comes back all NaN and leaves the other frames alone.
- A GPU fit that fails part way drains the runtime's streams before raising, so the next call runs normally; if they cannot
  be drained, the fitter refuses every later call.
- Threads: `fit` holds the fitter's lock, because every call reuses the fitter's buffers, identity and GPU streams.
- Memory: on the GPU, the arrays of a `Fitted` are views of one pinned host block per call, from a pool in
  `somafit.fitter` (`IDLE_PINNED_BYTES = 1 GiB`); the block goes back to the pool when the last array of the result is
  gone. Callers that retain many `Fitted` results should copy them (`np.array`); `dataforge` copies each hand into its
  own `HandFit` arrays immediately.
- The GPU is not bitwise repeatable from call to call (shared-memory atomics; neither is upstream). The CPU is, and its
  SIMD lanes (16, or 8 on macOS) match a single lane to f32 rounding.
- `device` is `gpu` or `cpu`. `gpu` is GPU 0 of the build's accelerator; on a machine without one, `HandFitter` raises
  `RuntimeError` (`somafit.gpu_available()` asks first: in Mojo 1.2.0 a `DeviceContext()` with no visible GPU segfaults).
