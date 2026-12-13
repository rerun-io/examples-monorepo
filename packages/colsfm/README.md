# colsfm

An open rebuild of NVIDIA cuSFM ([paper](https://arxiv.org/abs/2510.15271), [code](https://github.com/nvidia-isaac/PyCuSFM))
in Python on pycolmap: rig-aware structure from motion that **refines an initial trajectory** through cuSFM's eight stages
(keyframe selection, feature extraction, pair selection, matching, loop closure, pose graph, triangulation + bundle
adjustment with rig-extrinsic refinement, export). It reads a rig, its video and a starting trajectory from a Rerun catalog
segment, and writes the run back as a `/world/runs/colsfm` layer of that segment.

The stage specs, the reverse-engineering record and the full measurement history live in the source fork,
[pablovela5620/pyCuSFM](https://github.com/pablovela5620/pyCuSFM/tree/feat/pycolmap-open-pipeline) (branch
`feat/pycolmap-open-pipeline`: `NOTES.md`, `docs/spec/`, `docs/full-pipeline-results.md`). The cuSFM binaries are not part
of this package.

## Run it

```bash
pixi run -e colsfm colsfm-raco-export        # once: RaCo-ALIKED + LightGlue+ ONNX graphs -> the model directory
pixi run -e colsfm colsfm-download-flexglue  # once: FlexGlue's ONNX graphs (sha256-pinned) -> <model directory>/flexglue
pixi run -e colsfm colsfm-flexglue-fp8       # once: FlexGlue's FP8 matcher, calibrated on the Galileo frames (TensorRT backend)
pixi run -e colsfm colsfm-galileo            # r2b Galileo sample (downloaded by colsfm-download-galileo), default pipeline
pixi run -e colsfm colsfm-galileo-ablation   # COLMAP's own ALIKED + LightGlue, Ceres, no refinement, no loops
pixi run -e colsfm colsfm-robocap            # RoboCap fisheye segment s00000021 from the Spark catalog (slam_rs start)
pixi run -e colsfm colsfm-kitti06            # KITTI 06 from the Spark catalog (cuvslam layer start)
pixi run -e colsfm colsfm-walkthrough        # Galileo stage by stage, as a Rerun recording
```

The model directory is `$COLSFM_MODEL_DIR`, else this checkout's `packages/colsfm/data/models` when it already holds
graphs, else `~/.cache/colsfm/models`, shared by every worktree on the host (`colsfm.resolve_model_dir`).

`python tools/run.py catalog --help` lists the catalog source options (dataset, segment, cameras, stereo pairs, the entity
whose temporal `Transform3D` is the initial trajectory, stride, trim) and every pipeline knob.
`--source.frame-stride` defaults to 2 (every second frame of the reference camera; on an Insta360 cube layer, whose
framesets are every `cube_stride`-th video frame, every second frameset): half the run, Sim(3) ATE within 5 % of stride 1
(MSD MGO05 -1.3 %, EuRoC V1_01 -0.9 %, KITTI 06 +1.7 %, TartanAir P004 cube +3.6 %). Pass `--source.frame-stride 1` for every frame.

## The default pipeline and its ablations

| Knob | Default | Ablation |
|---|---|---|
| `--features-backend` | `raco` (RaCo-ALIKED, TensorRT) | `pycolmap` (COLMAP's ALIKED through ONNX Runtime; no engine) |
| `--matching-backend` | `flexglue` (FlexGlue on TensorRT, covisibility gate) | `guided_mnn`, `hybrid`, `raco_batched` (GPU options below), `raco` (LightGlue+, TensorRT, real SSC); `pycolmap` (COLMAP's LightGlue); `flexglue_ort` (COLMAP's ONNX Runtime FlexGlue, parity reference, image folders only) |
| `--ba-backend` | `caspar` (COLMAP's GPU bundle adjuster; reduced camera system, no closing Ceres solve) | `ceres`; `--caspar-ceres-polish` adds one Ceres global bundle adjustment after CASPAR; `--caspar-option reduced_camera_system=false` runs CASPAR's full-system PCG |
| `--optimize-extrinsics` | on (regularised, cuSFM's priors) | `--no-optimize-extrinsics`, `--no-regularised-extrinsics` |
| `--loop-closure` | on | `--no-loop-closure` |
| `--inference-runtime` | `tensorrt` (engines for RaCo, LightGlue+ and FlexGlue, on the GPU) | `onnxruntime`: the same graphs (FlexGlue: COLMAP's own fp32 ones) on ONNX Runtime's CPU provider, frames decoded on the CPU; no GPU and no engine, much slower |

The RaCo graphs are exported, not shipped: a run that cannot find them **stops** and names `colsfm-raco-export` (a silent
change of extractor would be a different experiment under the same name). TensorRT 11 builds strongly typed engines.
RaCo defaults to FP32/TF32. The optional FP16 rewrite keeps pixel arithmetic in FP32 and casts both sides of each
residual addition to the same type. If a size group includes an `OPENCV_FISHEYE` camera, the score and ranking
heads stay in FP32 for the whole group. This reduced trajectory error on TartanAir OldTownFall.
trtkit caches the graphs and engines per machine.

### Performance options

Run `pixi run --frozen -e colsfm-dev colsfm-build-bulk` once in the environment you use for reconstruction.
Repeat after changing COLMAP or `bulk.cpp`. Use `-e colsfm` for the production environment. This optional extension
scans points, tracks and colours in C++. The Python implementation remains available when the extension is absent.
The CASPAR probe caches successful results under `~/.cache/colsfm` for each binary, GPU and driver.

| Catalog option | Default | Effect |
|---|---|---|
| `--options.raco-precision fp16` | `fp32` | Use FP16 convolutions on TensorRT. Keypoint rankings can change. |
| `--options.raco-pinhole-max-side` | off | Limit the RaCo input for non-fisheye images to a multiple of 32, at least 256. Coordinates and colours use the original image. Smaller inputs can lose fine detail. |
| `--options.raco-batch-pixels` | 4,669,440 | Cap dynamic batches by pixel count. For 800×800 images, 5,120,000 allows eight and 10,240,000 allows sixteen. |
| `--options.skip-descriptor-db-write` | off | Store keypoints only. Requires RaCo, FlexGlue and `--options.no-loop-closure`. TensorRT also skips descriptor inference. |
| `--options.triangulation-min-gain-ratio` | 0 | Stop after a pass adds fewer observations than this fraction of pass zero. Zero retains the original stopping rule. |
| `--options.ba-rounds` | profile value | Change the number of outer BA rounds. This also changes the intermediate reprojection gates. |
| `--options.export-format` | `text` | Use `binary` for faster COLMAP output or `both` for readers that require text. |

## GPU matching with RaCo features

For a catalog run, set `--options.matching-backend` to one of the values below.
For a folder run, omit `options.` from the flags. These modes use CUDA and the
TensorRT pipeline. They keep up to 2,048 descriptors per image in GPU memory
(0.5 MiB per image plus keypoints, rays and workspace). Each mode sends matches
to COLMAP for verification and applies the same spatial cap as FlexGlue.

In a full run, extraction writes keypoints to SQLite and retains FP16
descriptors and ranking scores in memory through loop closure. The database
alone cannot replay descriptor matching. For a standalone extraction, leave
the feature cache unset to store descriptors in SQLite.

* `guided_mnn` uses the initial camera poses for every pair, including high
  roll. It compares unit rays from the calibrated camera model. For baselines
  up to 0.1 mm it checks rotation alone. The default 3° gate allows prior error.
  Matches must be mutual, have cosine similarity of at least 0.75 and pass a
  Lowe distance ratio of 0.85. A single candidate still has to pass the cosine
  gate. Adjust `--options.guided.tolerance-deg`, `--options.guided.min-cosine`
  and `--options.guided.ratio` for different priors or descriptor noise.
  Large roll or drift can leave few matches, particularly on loop candidates.
* `hybrid` uses that rule up to `--options.guided.roll-threshold-deg 30`.
  Above it, `--options.guided.high-roll-backend` selects `raco_batched`
  (default) or `flexglue`. LightGlue+ uses the strongest
  `--options.guided.high-roll-top-k` features per image (default 1024,
  range 1–2048). Each K needs a separate engine. With a standalone database
  it takes the first K rows because SQLite does not store RaCo scores.
  All match indices refer to the full database keypoint set.
* `raco_batched` runs LightGlue+ without pose guidance in batches of 16
  pairs and keeps scores above 0.3. The first use exports a separate ONNX
  graph using the RaCo LightGlue+ checkpoint from the torch hub cache
  (downloaded if absent). TensorRT builds a batch 1–32 engine from it.
  Attention uses FP16. Position encoding and final assignment use FP32.
  Padding participates in attention, but padded indices cannot reach COLMAP.

### Optional visual-inertial refinement

For the local Linux build, follow [the pyceres ABI overlay instructions](../../recipes/pyceres-src/README.md)
before running the IMU tests or enabling the solver. The locked pyceres cannot exchange Ceres objects with this pycolmap.

Use `--options.imu auto|on|off` (replaces `--options.use-imu`) to control visual-inertial bundle adjustment after the visual rounds.
The default `auto` requires overlapping catalog samples, a rig-to-IMU calibration (`rig_T_imu`), all four noise parameters, and an applied time shift.
Use `on` to allow default noise and an unknown shift. It fails without catalog samples or calibration. Use `off` to skip the probe.
The frame manifest identifies the recording. Include its IMU and sensor metadata layers when they are separate.
The reader pairs angular rates and specific force under `/world/rig_00/imu_00` on the video clock.
It skips gaps in coverage and frame intervals longer than `--options.vi-ba.max-imu-gap-s` (5 seconds).
In auto mode, missing streams leave the visual result unchanged.

VI-BA uses `--options.ba-num-threads` first, then a positive
`--options.num-threads`, then up to 16 CPU threads. The sparse Schur
solver threshold counts rig frames because all sensors share a pose.

The default solve holds metric scale and the IMU mount fixed. Use `--options.vi-ba.optimize-scale`
for an arbitrary-scale reconstruction. This scales the exported rig baselines too.
`--options.vi-ba.optimize-imu-from-cam` allows a camera-referenced rig to refine the IMU mount.
`summary.json` records the edge count, solve time, termination, gravity direction in the solver frame,
mean biases (rad/s and m/s²), and metres per visual unit under `vi_ba`.

## What it is built on

| Part | From |
|---|---|
| pycolmap with CASPAR + `OPENCV_FISHEYE` and fixed-calibration `FULL_OPENCV` Caspar adapters | ai-demos `colmap-caspar`: COLMAP main 137f216 with the patches in `recipes/colmap-src`, CUDA 13, sm_86/89/120 (linux-64) and sm_121 (linux-aarch64) |
| RaCo-ALIKED / LightGlue+ torch modules (export only) | `recipes/lightglue-onnx-src` (fabio-sim/LightGlue-ONNX @ d12b4ba) |
| TensorRT engine builds | `packages/trtkit` |
| Catalog rig, calibration and video readers, Umeyama | `packages/simplecv` |
| Pose graph and extrinsic refinement | pyceres 2.6 |

## Two modes

colsfm has two modes on one camera contract (`/world/rig_NN/cam_MM` camera nodes, or a calibration layer):

- **`run catalog`** refines a starting trajectory with cuSFM's eight stages. It needs the rig's calibration and a
  starting trajectory: `slam_rs` (RoboCap), cuVSLAM (KITTI) or any `/world/runs/<source>/rig` layer.
- **`calibrate`** makes the calibration when there is none: each camera's intrinsics and its pose in the rig, from a
  window of the segment, as a calibration layer under `/world/runs/colsfm_calibrate/rig`. It does not refine a
  trajectory.

### calibrate

```bash
pixi run -e colsfm colsfm-calibrate-robocap    # RoboCap Cap A s00000021, its factory calibration ignored
python tools/run.py calibrate --help           # segment, cameras, trims, --options.camera-model, --options.num-rig-frames
```

300 rig frames (default) on the reference camera's packets, colsfm's RaCo + FlexGlue on TensorRT, every camera of a
rig frame matched against every camera of it and of the next 5; COLMAP's global mapper without a rig from seed
intrinsics, `apply_rig_config`, and the global mapper again on the rig with the extrinsics and the intrinsics free. About
8 minutes for 4 fisheyes on the 5090.

What it does not solve: the rig frame is the first camera, and the translations are in the reconstruction's own scale
(the layer's root says `metric_scale=False`). `run catalog --source.calibration-entity` refuses such a calibration,
because with a metric trajectory in another rig frame (slam_rs: the IMU frame) every camera would land in the wrong
place. slam-rs always needs a calibration and stops without one.

Lessons carried over from pysfm (deleted; its `docs/workflow.md`, sections 7 and 9):

- Without cross-camera pairs of the same and nearby rig frames, the mapping without a rig splits into one model per
  camera: on a 4 x 50-frame rig, 601 vs 2601 cross-camera pairs and 0 vs 196 of 200 images registered.
- COLMAP's mappers discard a rig whose `sensor_from_rig` is unknown, so the first mapping runs on single images and the
  rig enters only after it (`apply_rig_config` with the model).
- Judge the first model by the rig it seeds, not by how it looks; compare extrinsics up to scale.
- A fisheye without a focal prior gives degenerate pairs in COLMAP's verification (a fundamental matrix cannot recover
  its focal length), so the fisheye seed is a prior.

Checked against the factory Kalibr calibrations of two RoboCaps (`tests/test_calibrate_golden.py`, 300 rig frames, 4
fisheyes each): every image registers, and per camera the estimate reprojects at 1.5-1.9 px against 1.9-9.2 px with the
factory calibration held on the same observations (Cap A s00000021, Cap B s00000028).

## Tests

```bash
pixi run -e colsfm-dev --frozen tests              # unit lane (synthetic scenes, no GPU or data)
pixi run -e colsfm-dev --frozen tests-integration  # GPU, Galileo sample, RaCo engines, catalog
pixi run -e colsfm-dev --frozen tests-golden       # Galileo + KITTI 06 parity bands
pixi run -e colsfm-dev --frozen gate
```
