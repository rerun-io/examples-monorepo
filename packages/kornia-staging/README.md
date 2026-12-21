# kornia-staging

Rust code prepared for the Kornia organization lives here until it lands upstream.
Consumers use Cargo path dependencies into this workspace. This package never
imports slam-rs, robocap-live, handfit, or gsplat-rust-renderer.

## Rules

- Each crate and module has a named upstream destination. Use Kornia types,
  typed errors, destination image buffers, public API documentation, doctests,
  unit tests, and Criterion benches for performance-critical kernels on entry.
- Rewire consumers in the same change. Pure moves must preserve output bytes;
  numerical changes must pass the agreed accuracy bounds and golden tests.
- When an item lands upstream, bump the upstream dependency, swap consumer
  imports, and delete the staged item in one change. If upstream rejects an
  item, keep it here and mark it `not going upstream` with the reason.
- Track every staged item in the table below, including its upstream issue or PR.
  Add crates when their first item lands.
- Land prerequisites before their consumers: Scalar, algebra kernels, cameras/pose,
  image operators/tracking, then SLAM, sensors, and GPU backends.

## Destinations

CPU crates are default workspace members;
GPU, IO and sensor-IIO are opt-in members for bare Cargo commands.
Module paths mirror the destination module paths.

| Crate | Destination repository / crate |
| --- | --- |
| kornia-staging-imgproc | kornia-rs / kornia-imgproc |
| kornia-staging-3d | kornia-rs / kornia-3d |
| kornia-staging-algebra | kornia-rs / kornia-algebra |
| kornia-staging-io | kornia-rs / kornia-io |
| kornia-staging-vt | kornia-rs / kornia-io (shared Apple VideoToolbox format + session crate) |
| kornia-staging-sensors | kornia-slam / kornia-sensors |
| kornia-staging-slam | kornia-slam |
| kornia-staging-sensor-iio | sensor-rt / proposed sensor-iio |
| kornia-staging-gpu | proposed kornia-gpu |
| kornia-staging-bow | kornia-rs / kornia-bow |

## Checks

From the repository root:

```sh
pixi run -e kornia-staging-dev --frozen gate
```

The gate checks Rust formatting, Clippy with warnings denied, workspace tests,
and doctests for every workspace member except GPU, in both feature modes,
plus Python patch-preparation tests.
Run `pixi run -e kornia-staging-dev --frozen kornia-staging-gpu-test`
for the opt-in GPU tests and Clippy on the host device.
Run `pixi run -e kornia-staging-dev --frozen kornia-staging-golden` for the golden
parity tests (Basalt BRIEF, matcher, HashBoW) in `golden/`, a
test-only Cargo workspace without a destination: it reads third-party reference outputs stored as `.rrd`
on the NAS, skips when they are absent, and stays out of the gate's build.
CPU-only bare Cargo commands also require these workspace patches.
Prepare the pinned CubeCL trees with `kornia-staging-patch-deps` before bare Cargo;
consumer workspace roots must repeat the three `[patch.crates-io]` overrides. Run each affected consumer's gate
and its required numeric checks before committing a staged item.

The GPU gate also tests the patched wgpu poll scheduler. On a fresh Cargo home,
fetch its standalone test dependencies once with `cargo fetch --locked --manifest-path
packages/kornia-staging/target/patch/cubecl-wgpu-0.11.0-pre.3/Cargo.toml` after patch preparation.

Archived Lean 4 proofs and receipts for the FAST/pyramid/scan/window scalar reference functions are stored in the NAS archive (`/mnt/nas/ssd-8tb/scratch/slam-rs-anneal-2x/proofs-archive-21401816e/`, commit `21401816e`).

## Numerical layouts

Camera Jacobian arrays use `[row][column]`: two pixel rows, with three point
columns or the model's intrinsic-parameter columns. Other matrix arrays use
`[column][row]`, matching nalgebra/glam storage. Lie and factor boundaries use
nalgebra types directly. Conversions at camera boundaries change storage only.

## Tracking

| Item | From | Destination repo/crate/module | Status | Upstream issue/PR |
| --- | --- | --- | --- | --- |
| Sealed f32/f64 Scalar and Sophus constants | slam-rs Scalar; W1 camera precision | kornia-rs / kornia-algebra / scalar | staged | - |
| Pivoted fixed-size LDLT | slam-rs `ldlt.rs` | kornia-rs / kornia-algebra / linalg::ldlt | staged | - |
| RigidTransform/Rotation3, Lie precision and update extensions (Sophus Taylor branches) | slam-rs `lie.rs` | kornia-rs / kornia-algebra / lie | staged | - |
| Householder QR and scaled Givens with slice storage and scratch | slam-rs `qr.rs` | kornia-rs / kornia-algebra / linalg::qr | staged | - |
| Rank-aware square-root marginalization | slam-rs `marg/helper.rs` | kornia-rs / kornia-algebra / optim::solvers | staged | - |
| One scaled dense damped solve attempt | slam-rs estimator/optimize.rs | kornia-rs / kornia-algebra / optim::solvers | staged | - |
| LM extension functions: Marquardt scaling, Nielsen damping and quadratic prediction, for the existing upstream solver | handfit `lm.rs`, `scale.rs` | kornia-rs / kornia-algebra / optim::solvers | staged | [#1096](https://github.com/kornia/kornia-rs/issues/1096), [#700](https://github.com/kornia/kornia-rs/issues/700) |
| Shared Levenberg–Marquardt driver, Nielsen damping and quadratic prediction; handfit pose and scale solves | handfit `lm.rs`, `scale.rs`; finite-problem Levenberg damping/iterate parity | kornia-rs / kornia-algebra / optim::solvers | staged | [#1096](https://github.com/kornia/kornia-rs/issues/1096) |
| Camera trait, pinhole, robust KB4; ProjectionReject extends upstream with OutsideDomain/NonFinite | slam-rs camera.rs; robocap-live kornia_ext/fisheye.rs | kornia-rs / kornia-3d / camera | staged | [#822](https://github.com/kornia/kornia-rs/issues/822), [#481](https://github.com/kornia/kornia-rs/issues/481) |
| Brown4/5/8/12/14, analytic derivatives and robust inverse | slam-rs radtan8; simplecv Brown–Conrady | kornia-rs / kornia-3d / camera | staged | - |
| Fisheye624 / Fisheye62, analytic derivatives and robust inverse | simplecv fisheye624.py; handfit SymForce test oracles | kornia-rs / kornia-3d / camera | staged | - |
| Double sphere and EUCM, closed-form inverse, Basalt validity domains incl. rear rays | slam-rs Basalt `ds`/`eucm` and catalog `double_sphere`/`eucm` cameras (TUM-VI, EuRoC) | kornia-rs / kornia-3d / camera | staged | - |
| Equirectangular panorama and longitude-window tile, poles rejected | slam-rs catalog `equirectangular` cameras (360 lane); COLMAP EQUIRECTANGULAR | kornia-rs / kornia-3d / camera | staged | - |
| Mei (unified sphere) camera with the Insta360 V3/V6 radial, tangential and thin-prism distortion: projection, point Jacobian, iterative inverse, rear rays to a stated half field (device kernel below); the Insta360 factory lens string as a camera format (`formats::insta360`, one `Mei` and one rig pose per lens) | new (slam-rs fisheye/360, Insta360 dual-fisheye ingest) | kornia-rs / kornia-3d / camera::mei, camera::formats | staged | - |
| `CameraModelKind::<f64>::to_f32`: every parameter narrowed with `as f32`, `None` when the narrowed camera is invalid | slam-rs `backend::gba` (`cast_model`) | kornia-rs / kornia-3d / camera | staged | - |
| Canonical serde tags; COLMAP and Basalt converters | camera crosswalk research; slam-rs calibration schemas | kornia-rs / kornia-3d / camera::formats | staged | - |
| Virtual pinhole maps and opt-in approximate KB4 f32/NEON kernel | robocap-live kornia_ext/virtual_camera | kornia-rs / kornia-3d / camera::virtual_camera | staged | - |
| Bearing triangulation and stereographic chart | slam-rs `landmark.rs`, `ba_base.rs` | kornia-rs / kornia-3d / pose | staged | - |
| Generalized (non-central) 3-point absolute pose (GP3P), tangent-plane refinement on the staged LM driver; seeded adaptive RANSAC with an optional acceptance-ratio bound (feature `ransac`; a copy of upstream `kornia_3d::ransac`'s serial driver, checked draw for draw under `kornia-3d-interop`, so slam-rs's back end needs no kornia-3d and no faer; delete the copy when kornia-3d makes faer optional, i.e. puts essential/homography/triangulation_ext/linalg behind a feature) | RootSLAM `loop_closing.cpp` `estimateAbsolutePose` (OpenGV GP3P); slam-rs `backend::loop_closing` | kornia-rs / kornia-3d / pose::gp3p, ransac::estimators | staged | - |
| Inverted-file bag-of-words database with DBoW2's L1 query (`queryL1`) | dpretrieval `crates/dbow` (DBoW2 `TemplatedDatabase`) | kornia-rs / kornia-bow / database | staged | - |
| Database entry removal and filtered query (f64 score sums) | RootSLAM `hash_bow.h` (`HashBowST::remove_from_database`, time filter) | kornia-rs / kornia-bow / database | staged | - |
| HashBoW: vocabulary-free 16-bit words of permuted descriptor bits, L1 term frequencies, frame/camera keys, minimum-age filter, frame removal; always sorted, per-frame top N | RootSLAM `hash_bow.h` | kornia-rs / kornia-bow / hash_bow | staged | - |
| Seeded hierarchical k-means vocabulary for float descriptors (`[f32; D]`, squared L2): k-means++ then Lloyd iterations per node, one ChaCha8 stream per node so the tree is thread-count independent, greedy-descent words, TF-IDF (`ln(n_images / df)`) L1-normalized bags of words, dense L1 score matrix (`similarity_matrix`, equal to `Database` scores). colsfm uses it through `packages/bow-vocab`, whose `extra-input-globs` cover this crate, so an edit here rebuilds the binding | colsfm `vocab_tree.py` (cuSfM per-run vocabulary, arXiv 2510.15271 3.2-3.3); kornia-bow `Vocabulary::train` has no Lloyd iterations and no seed | kornia-rs / kornia-bow / vocabulary | staged | - |
| Integer area resize | slam-rs `area.rs`, `area/kernels.rs` | kornia-rs / kornia-imgproc / resize | staged | - |
| 4x4 pooling | robocap-live `kornia_ext/pool.rs` | kornia-rs / kornia-imgproc / resize | staged | - |
| Scaled zero-border bilinear remap | robocap-live `kornia_ext/remap.rs` | kornia-rs / kornia-imgproc / interpolation::remap | staged | - |
| Heatmap peaks | robocap-live `kornia_ext/heatmap.rs` | kornia-rs / kornia-imgproc / features | staged | - |
| 256-bit Hamming (`kornia_imgproc::features::hamming_distance`) and mutual matcher with strict ties; oriented rBRIEF at caller keypoints moved to upstream patch `patches/kornia-imgproc-4414701-orb-describe-u8.patch` (`OrbDetector::describe_u8_into`) | RootSLAM `keypoints.cpp` (`matchDescriptors`) | kornia-rs / kornia-imgproc / features | staged / upstream patch | - |
| Minimum enclosing circle | robocap-live `hands/circles.rs` | kornia-rs / kornia-imgproc / contours::min_enclosing_circle | staged | - |
| Strided u8-shift8 ingestion and sparse u16 bilinear values/gradients (dense conversion uses upstream cast_and_scale) | slam-rs `image.rs` | kornia-rs / kornia-imgproc / color, interpolation | staged | - |
| Floor-halved integer u16 Gaussian downsampling and reusable PyramidPlanU16 | slam-rs `pyramid.rs` | kornia-rs / kornia-imgproc / `pyramid` | staged | - |
| Dual-fisheye to equirectangular hemisphere tiles: fixed-point LUT, integer bilinear remap, viewing panorama | new (slam-rs 360 lane, Insta360 dual-fisheye ingest) | kornia-rs / kornia-imgproc / `panorama` | staged | - |
| Dequeue rejection metadata and matcher emission observer | RoboCap split investigation | kornia-staging-io / v4l::mplane; kornia-staging-sensors / matcher | staged | - |
| Centered FAST cells, band scans, masks and deterministic selection | slam-rs `frontend/detect*`, `frontend/cell.rs` | kornia-rs / kornia-imgproc / `features` (private kernels; explicit backend module) | staged | - |
| Mean-normalized SE(2) patches and sealed sampling patterns (private Sophus-style exponential preserves normalization and cubic small-angle term) | slam-rs `frontend/{patch,patterns,se2,simd,ldlt}.rs` | kornia-rs / kornia-imgproc / `optical_flow::patch_se2` | staged | - |
| Stateless forward/backward CPU patch tracking and reusable storage | slam-rs `frontend/tracker/cpu.rs`, `patch_soa.rs`, `storage.rs` | kornia-rs / kornia-imgproc / `optical_flow::patch_tracker` | staged | - |
| Batched tracking protocol and identity-keyed template caches | slam-rs `frontend/tracker.rs`, `tracker/cpu.rs` | kornia-slam / kornia-slam / `tracking::optical_flow` | staged | - |
| IIO scan decoder and configurable Linux RAII buffer owner | robocap-recorder `iio.rs`, `device.rs`; robocap-live `capture/iio.rs`, `capture/device.rs` | sensor-rt / sensor-iio | staged | - |
| Rust MPLANE capture (no C), clock flags, leased MMAP planes, DMA-BUF `VIDIOC_EXPBUF` export, and copied/borrowed luma | robocap-live `capture/camera.rs`, `v4l2_mplane.c`; robocap-recorder `camera.rs`, `native/camera.c` (C cores ported to Rust) | kornia-rs / kornia-io / v4l::mplane | staged | - |
| Annex-B splitter, subprocess H.264 encoder, direct Rockchip MPP DMA-BUF encoder (`dlopen`), and unified `H264Encoder` | robocap-live `log/video.rs`, `log/mpp_direct.rs` | kornia-rs / kornia-io::video | staged | - |
| H.264/AV1 packets to borrowed luma planes with explicit limited/full/unknown range | slam-rs-cli decode.rs + native/dav1d.c | kornia-rs / kornia-io::video | staged | - |
| Minimal MP4 demuxer (HEVC tracks), HEVC Annex B remux, Insta360 `.insv` trailer and clip reader | new (slam-rs fisheye/360) | kornia-rs / kornia-io::container | staged | - |
| N-camera body rig and IMU corrections | slam-rs calib.rs, robocap-live frame.rs | kornia-slam / kornia-sensors::rig | deferred: no consumer reads it | - |
| Runtime frames, IMU combiner and timestamp matcher | `robocap-types`, `robocap-live/{source,capture}` + `robocap-recorder/live_slam.rs` | kornia-slam `kornia-sensors` (`imu` module and frame exports) | staged | - |
| Nanosecond midpoint preintegrator; proposal to reconcile with upstream PreintegratedImu | slam-rs `imu/preintegration.rs` | kornia-slam / kornia-sensors / imu | staged | - |
| Hosted reprojection, relative pose and pixel-space IRLS Huber weighting (not RobustLoss::rho) | slam-rs `ba_base.rs` | kornia-slam / kornia-slam / factors | staged | - |
| Per-landmark Householder/Givens elimination and back-substitution | slam-rs `linearize/landmark_block.rs` | kornia-slam / kornia-slam / sqrt_ba | staged | - |
| Absolute-QR assembly and deterministic dense reduction | `slam-rs/linearize/{abs_qr,dense_hb}.rs`, `ba_base.rs` prior kernels | kornia-slam / kornia-slam / `sqrt_ba` | staged | - |
| Visual-inertial initialisation from a moving window for multi-centre rigs and any bearing model: track consensus, gravity-norm-constrained closed form, gyro/accel bias refinement, typed verdict; its own window preintegration (every frame from `t_0`, f64, no covariance), not kornia-sensors' keyframe-interval one | new for the slam-rs fisheye/360 inertial bootstrap (Martinelli 2014; Kaiser et al. 2017) | kornia-slam / kornia-slam / `init::inertial` | staged | - |
| SE(3) pose-graph optimization: RootSLAM's Ceres `PoseGraph3dErrorTerm` residual with analytic Jacobians, exact minimum-degree block-sparse f64 Cholesky over 6x6 blocks, LM with fixed-pose gauge, per-edge information and RootSLAM's keep-first rule for parallel edges (replaces upstream kornia-3d's dense, numeric-Jacobian `pgo` for map-sized graphs) | RootSLAM `loop_closing.cpp` / `loop_closing.h` Ceres PGO | kornia-slam / kornia-slam / `pgo` | staged | - |
| Global square-root BA in f32: landmark QR blocks, Givens landmark damping with exact undo, Jacobi scaling, implicit block-Jacobi PCG with a pose-major reduction, LM, rootba rel-pose rows | RootSLAM `thirdparty/rootba` (`qr/`, `solver/linearizor_qr.cpp`, `rel_pose_block.hpp`) | kornia-slam / kornia-slam / `sqrt_ba::{global, damping, pcg, rel_pose}`; goldens vs rootba `bal`: `pixi run -e kornia-staging --frozen kornia-staging-gba-golden` | staged | - |
| CubeCL runtime, storage/subgroup probes and typed failures; pinned patch preparation | slam-rs `gpu/runtime.rs`, patches and prepare helper | proposed kornia-gpu / runtime; CubeCL patches | staged | [#1135](https://github.com/kornia/kornia-rs/issues/1135), [#1139](https://github.com/kornia/kornia-rs/issues/1139) |
| Device channel: park the idle worker, unpark on publication | cubecl-common 0.11.0-pre.3 `device/handle/channel.rs` | cubecl-common | staged (temporary patch); fixed upstream in tracel-ai/cubecl#1806 (0.11.3); drop at the next bump | [tracel-ai/cubecl#1806](https://github.com/tracel-ai/cubecl/pull/1806) |
| Wgpu polling wakeup | cubecl-wgpu 0.11.0-pre.3 compute/{poll,stream,timings} | cubecl-wgpu | staged (temporary patch) | - |
| Vulkan 1.1 and Qualcomm Adreno 740: buffer device addresses through `VK_KHR_buffer_device_address`, compute builtins as separate `Input` variables | cubecl-wgpu 0.11.0-pre.3 `backend/vulkan.rs`; cubecl-spirv 0.11.0-pre.3 `ops/builtin.rs`, `compiler.rs` | cubecl-wgpu, cubecl-spirv | staged (temporary patch); the builtins part is a backport of tracel-ai/cubecl#1872; drop at >= 0.12.0-pre.1 | [tracel-ai/cubecl#1872](https://github.com/tracel-ai/cubecl/pull/1872) |
| Persistent Metal (MSL) shader source cache (`patches/cubecl-wgpu-0.11.0-pre.3-msl-cache.patch`) | cubecl-wgpu 0.11.0-pre.3 `compiler/wgsl.rs`, `compute/server.rs` | cubecl-wgpu | staged (temporary patch) | - |
| Single-submit compute + readback fold (`patches/cubecl-wgpu-0.11.0-pre.3-read-single-submit.patch`) | cubecl-wgpu 0.11.0-pre.3 `compute/{schedule,server,stream}.rs` | cubecl-wgpu | staged (temporary patch) | - |
| Coalesced multi-resource staging readback (`patches/cubecl-wgpu-0.11.0-pre.3-coalesced-readback.patch`) | cubecl-wgpu 0.11.0-pre.3 `compute/{controller,stream}.rs` | cubecl-wgpu | staged (temporary patch) | - |
| Encoder-ordered `StagingBelt` uploads (`patches/cubecl-wgpu-0.11.0-pre.3-staging-belt-uploads.patch`) | cubecl-wgpu 0.11.0-pre.3 `compute/stream.rs` | cubecl-wgpu | staged (temporary patch) | - |
| Per-stream `wgpu::BindGroup` cache with dealloc-epoch invalidation (`patches/cubecl-wgpu-0.11.0-pre.3-bind-group-cache.patch`) | cubecl-wgpu 0.11.0-pre.3 `compute/{server,storage,stream}.rs` | cubecl-wgpu | staged (temporary patch) | - |
| Persistent u16 GPU pyramids | slam-rs `gpu/pyramid.rs`, `gpu/kernels/pyramid.rs` | proposed kornia-gpu / `pyramid` | staged | [#1135](https://github.com/kornia/kornia-rs/issues/1135), [#1139](https://github.com/kornia/kornia-rs/issues/1139) |
| GPU FAST scan and packed cell selection | slam-rs `gpu/detect`, FAST and cell kernels | proposed kornia-gpu / `features` | staged | [#1135](https://github.com/kornia/kornia-rs/issues/1135), [#1139](https://github.com/kornia/kornia-rs/issues/1139) |
| Fused forward/backward SE(2) KLT, persistent dispatch storage and finite/trig helpers | slam-rs `gpu/kernels/klt_fused.rs`, reusable parts of `gpu/track*` | proposed kornia-gpu / `optical_flow` | staged | [#1135](https://github.com/kornia/kornia-rs/issues/1135), [#1139](https://github.com/kornia/kornia-rs/issues/1139) |
| Checked GPU transfers, readback lookahead and exclusive execution | slam-rs `gpu/submission.rs` (generic part) | proposed kornia-gpu / `transfer` | staged | [#1135](https://github.com/kornia/kornia-rs/issues/1135), [#1139](https://github.com/kornia/kornia-rs/issues/1139) |
| Brown8 GPU projection and robust damped inverse with CPU validity rules | slam-rs `gpu/kernels/onewait.rs`; staged CPU camera | proposed kornia-gpu / `camera` | staged | [#1135](https://github.com/kornia/kornia-rs/issues/1135), [#1139](https://github.com/kornia/kornia-rs/issues/1139) |
| GPU KB4 (bracketed inverse, rear rays to the branch end), double sphere, EUCM, equirectangular and Mei (V3 and V6 in one V6 layout, damped-Newton inverse, rear rays to the half field) cameras; point Jacobians for every model incl. Brown8; `DeviceCamera` packer and comptime model dispatch | slam-rs one-wait stereo guesses for fisheye rigs; RootSLAM device back end | proposed kornia-gpu / `camera` | staged | [#1135](https://github.com/kornia/kornia-rs/issues/1135), [#1139](https://github.com/kornia/kornia-rs/issues/1139) |
| GPU dual-fisheye stitch: CPU-built fixed-point tile tables uploaded once, lens level-1 reduction (fused ingest without level 0), integer bilinear gather into tile level 0, bit-exact with the CPU `panorama::remap_tile` | slam-rs 360 lane (Insta360 dual-fisheye ingest) | proposed kornia-gpu / `stitch`, `pyramid` | staged | [#1135](https://github.com/kornia/kornia-rs/issues/1135), [#1139](https://github.com/kornia/kornia-rs/issues/1139) |
