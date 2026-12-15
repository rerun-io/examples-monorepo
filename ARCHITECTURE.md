# K1 Real-Time Stereo Gaussian Splatting SLAM — Architecture

## Runtime Rule (Portability First)
**All runtime code is pure Rust** (`wgpu`/Brush/CubeCL, `slam-rs` crates, Rerun Rust SDK `SogSplats3D`). Zero Python, zero PyTorch, and zero CUDA appear anywhere in the runtime path. On Booster K1, stereo depth comes from the C++ QNN HTP runtime (`packages/k1-stereo/runtime/k1_stereo_qnn`, Hexagon NPU); on non-K1 hosts, recorded metric depth and VIO poses stream from `.rrd` / prepared manifests. Python is restricted strictly to offline dataset preparation, report plotting, and monorepo CI tooling (`k1_splat/`).

## Monorepo Reuse & Boundaries
- **`recipes/brush-src` (`1388f74c` + 4 patches):** Shared with `packages/gsplat-rust-renderer` (`gsplat-train`, `gsplat-core`, `gsplat-cli`, `gsplat-viewer`). Our three additive patches fix two upstream `RT8` fisheye shader bugs (`brush-1388f74c-rt8-corner-cull.patch`, `brush-1388f74c-rt8-gradient.patch`) and add STBN zero-gradient tile compaction (`brush-1388f74c-stbn-skip.patch`) without changing `gsplat-rust-renderer` behavior. Rebased patches for upstream Brush `94ee1d8f` (`#512 SnugBox/AccuTile`, `#565 native CubeCL Metal`, Burn `0.23.0-pre.2`) are staged in `packages/k1-splat/patches-94ee1d8f/` so the monorepo can bump `brush-src` and `gsplat-rust-renderer` together cleanly.
- **`packages/canonical-viewer` (`rerun-canonical`) & `gsplat-viewer` (`SogSplats3D`):** `k1-splat-core/src/sog.rs` encodes Brush splats in pure Rust (Morton Z-order, 16-bit sym-log means, smallest-three quaternions, 256-entry scale/SH0 codebooks, median-cut SH palette, lossless VP8L WebP) matching `gsplat_core::sog` and `gsplat_viewer::sog` byte-for-byte. Every `.rrd` opens in `rerun-canonical` using its subgroup compute SOG visualizer with zero fallback.
- **`packages/k1-splat` (`k1-splat-core`, `k1-splat-cli`, standalone `k1-splat-probe`):** Incremental & camera-rate live trainer over Brush/wgpu, plus a `7.58 MB` stripped aarch64 Vulkan probe binary (`k1-splat-probe`) fitting inside the K1's `<= 9 MiB` single-transfer limit.

## Pipeline Stages (Stipple `2608.00931v2` + PERF-GS on Brush / wgpu, Pure Rust)

```
+-----------------------------------------------------------------------------------+
| 1. Sensor & Front-End Streams (60 fps Proven on Booster K1; Zero Python/CUDA)     |
|   • Horizon X5 Camera:                                                            |
|     - On-robot default: Hardware GDC-rectified 544x448 pinhole (104.6° HFOV =     |
|       92.4% raw HFOV, 5.7x fewer pixels, zero QCS8550 rectification cost)         |
|     - Wide-FOV rigs (>130°): Native KB4 (TUM-VI 153.8°, 2.04x sr) / RT8 fisheye   |
|   • Lane A [Adreno 740 Vulkan + Big Cores 3,6,7]: slam-rs VI-SLAM                 |
|     -> 6-DoF keyframe poses, landmarks, rigid loop-closure pose corrections       |
|   • Lane B [Hexagon HTP v73 NPU + Little Cores 0,1,2]: k1_stereo_qnn (LAS2-S)     |
|     -> 60 fps 544x448 metric stereo depth Z(u,v) (0% GPU load; 33.94 dB map)      |
+-----------------------------------------------------------------------------------+
                                        |
                                        v  Camera-Rate Async Capture Thread (live.rs)
+-----------------------------------------------------------------------------------+
| 2. Waiting Pool, Batch Orchestrator & Real-K1 GPU Thermal Governor (Rust)         |
|   • Low-latency waiting pool (Mutex + Condvar): triggers on >=1 keyframe or 80 ms |
|     wait (prep=0, post_seed=2, post_prune=0, morton every 4 batches); golden-ratio|
|     idle replay refines full trajectory -> 4.8–30.4 ms median latency across GPUs |
|   • Real-K1 ThermalGovernor (thermal.rs — GPU zones ONLY: gpuss*/gpu*, ignores    |
|     92–95 °C CPU idle! + rolling self-load duty tracker):                         |
|     - <=86 °C Normal (<=15% added GPU duty; K1 GPU idles ~82 °C under slam-rs)    |
|     - 86–89 °C Throttled (linear duty ramp 15% -> 5% at 88 °C)                    |
|     - >=89 °C Hard Deferred (0% duty; 3 °C below 92 °C abort; resume <=85 °C)      |
|     - CPU cores {4,5} never pinned; zero robot control / ROS topics touched       |
|   • Online Loop Closure: apply_pose_revisions rigidly updates anchored Gaussians  |
|     on GPU (T_new * T_old^-1, 2.4–2.7 ms for 50k splats, Adam moments preserved)  |
+-----------------------------------------------------------------------------------+
                                        |
                                        v
+-----------------------------------------------------------------------------------+
| 3. Incremental Brush Trainer (Patched Brush 1388f74c, CubeCL/wgpu, Pure Rust)     |
|   • Camera Models: Pinhole | KB4 Fisheye | Patched RT8 (25/25 K1 corners,         |
|     0.0087 px centroid err, 0.176% corner gradient err)                           |
|   • Stipple Batch Loop: 0.5x pyramid prep burst -> render-error/alpha seeding ->  |
|     metric depth unprojection + 0.05 m voxel dedup -> post-seed burst -> budget   |
|     prune to B (with 5% overshoot) -> post-prune burst -> idle refinement         |
|   • PERF-GS Speed-Ups (Vulkan/Metal, Zero CUDA):                                  |
|     - SH degree reduction (SH3 -> SH1/SH0), Morton Z-order splat+moment sorting   |
|     - Pure-Rust 64-slice STBN 25% sparse pixel supervision + compacted nonzero    |
|       backward rasterizer (with empty-tile count==0 early-exit guard)             |
|     - Single-pass 11x11 SSIM context + DashGaussian coarse-to-fine schedule       |
|   • Online Sensor Calibration (Stipple §3.5): shared radial vignette V(r) +       |
|     per-view affine exposure (a_i, b_i) w/ Huber mean reg (+0.62 dB KB4 full,     |
|     +0.72 dB matched-content vs rectified PLY on TUM-VI)                          |
+-----------------------------------------------------------------------------------+
                                        |
                                        v
+-----------------------------------------------------------------------------------+
| 4. Canonical Rerun Viewer (rerun-canonical) SOG Live Map & Holdout Eval (Rust)    |
|   • Pure-Rust SOG v2 encoder (sog.rs) + AV1 VideoStream & 10-bit AV1 DepthVideo   |
|     (compact_rrd.py / depth-video-viewer): plays back growing live map in         |
|     rerun-canonical at 5.92 MB (18.2x smaller than 107.8 MB raw; 3.5 ms decode)   |
|   • Strict FrameSplit::Holdout-only eval: PSNR, 11x11 SSIM, VGG LPIPS, matched-   |
|     content cross-camera eval (fisheye_eval.rs), zero post-sequence training      |
+-----------------------------------------------------------------------------------+
```
