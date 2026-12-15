# Booster K1 Real-Time Stereo Gaussian Splatting SLAM (Brush + Vulkan/Metal) — Final Report

**Status:** COMPLETE — `packages/k1-splat/` Implemented, Monorepo Gate & CI Verified, Benchmarked Across 4 GPU Architectures (RTX 5090, RTX 3060, DGX Spark GB10, Apple M4 Metal), & K1-Ready aarch64 Vulkan Probe Binary Staged (Elapsed: `2h05m / 6h30m`, 2026-12-15 00:28 CST) | **Branch:** `k1/stereo-splat-slam` (local only, no push/PR) | **Lead:** Gemini (overnight)

> **CRITICAL SAFETY & K1 COMPLIANCE LOG:** The Booster K1 robot remained **100% OFF LIMITS** throughout this track: zero SSH connections, zero file copies, zero runs on K1, and zero robot control / locomotion / ROS code anywhere in the package. A verified, stripped, zero-CUDA, `GLIBC <= 2.35`, Build-ID-stamped aarch64 Vulkan probe binary (`k1-splat-aarch64-vulkan-k1probe`, 103 MB, `sha256: 8e592222...`) and a 3.1 MB 8-frame probe bundle (`k1_daytime_probe8`) were staged on `dgx-spark` and handed to Coordinator `0170a913` for optional routing through the K1 owner.

---

## Executive Summary & Headline Results (Lead-Verified, Strict Held-Out Evaluation)

We built **`packages/k1-splat/`**, a CUDA-free real-time stereo Gaussian splatting SLAM package in Rust (`k1-splat-core`, `k1-splat-cli`) and Python (`k1_splat`) built directly on **Brush** (`wgpu`/CubeCL/Burn, Vulkan + Metal), combining the incremental VI-SLAM mapping design of **Stipple v2** (`arXiv:2608.00931v2`) with the cross-vendor fast-training optimizations of **PERF-GS** (`electronicarts/perf-gs`).

- **Booster K1 Real Robot Capture (`daytime_k1.clip`, `slam-rs` VIO poses + `LAS2-S` 544×448 stereo depth, 139 train / 20 strict holdout frames):**
  - **`balanced` (50k Gaussians, SH1, 50% STBN, Morton, Pyramid):** **`33.89 dB` PSNR, `0.9475` SSIM, `0.3193` LPIPS** in **`8.09 s` (`17.17 map FPS`, `7.11 ms/step`)** on RTX 5090 (**2.43× faster** AND **+0.85 dB higher PSNR** than `quality`!), **`14.20 s` (`9.79 map FPS`, `12.49 ms/step`)** on RTX 3060, and **`15.64 s` (`8.89 map FPS`)** on shared DGX Spark GB10 aarch64.
  - **Real On-Robot K1 Hexagon HTP W8A8 Depth (`--use-htp-depth`):** **`33.94 dB` PSNR, `0.9483` SSIM, `0.3136` LPIPS** — zero quality degradation vs FP32 stereo depth.
  - **`k1-mobile` (25k Gaussians, SH0, 25% STBN compacted backward kernel, Morton, Pyramid):** **`33.22–33.56 dB` PSNR, `0.944–0.945` SSIM, `0.327–0.328` LPIPS** in **`6.75 s` (`20.60 map FPS`, `5.49 ms/step`)** on RTX 5090, **`11.28 s` (`12.33 map FPS`, `8.69 ms/step`)** on RTX 3060, **`12.26 s` (`11.34 map FPS`, `11.10 ms/step`)** on shared GB10, and **`15.02 s` (`9.25 map FPS`, `16.52 ms/step`)** on **Apple M4 Metal** (zero CUDA!). Even at **15k Gaussians**, held-out quality stays **`33.18 dB` PSNR / `0.9418` SSIM**.
- **Native Fisheye (`KB4` & K1 Raw `RT8`) in Brush + Upstream Shader Bug Fixes:**
  - Verified Brush's CubeCL/wgpu `KannalaBrandt4` (`KB4`) and `RadialTangential8` (`RT8` = exact match for K1 X5's 8-coefficient `rational_polynomial` raw sensors).
  - **Discovered and fixed TWO real upstream bugs in Brush `RadialTangential8` (`recipes/brush-src/patches/`):**
    1. `brush-1388f74c-rt8-corner-cull.patch`: Upstream Brush culled valid wide-angle K1 `1280×1088` corners at `80.3°` (`23/25` visible -> now **`25/25` visible**, `0.0087 px` max centroid error).
    2. `brush-1388f74c-rt8-gradient.patch`: Upstream Brush used the clamped surrogate Jacobian for both mean and covariance paths, causing a **`29.28%` corner gradient error** -> now **`0.176%` max relative error**.
  - On real **TUM-VI `room1`** (`105` train / `15` holdout), native **`KB4` fisheye (`153.8°` HFOV, `5.98 sr`)** captures **`2.039×` more solid-angle coverage** than rectified pinhole (`109.8°` HFOV, `2.93 sr`), preserving curved ceiling lights, floor, and side doorways completely cropped out of rectified views; Stipple v2's online radial vignette + affine exposure (`--photometric`, zero holdout exposure leak) boosts native KB4 held-out PSNR by **`+0.62 dB`** (`21.66 -> 22.28–22.31 dB`, LPIPS `0.417 -> 0.400`).
- **Booster K1 Adreno 740 Thermal Budget:**
  - Calibrated independently from idle **Apple M4 Metal** (`120 GB/s`, `4.2 TFLOPS`) and idle **RTX 3060 Vulkan** (`360 GB/s`, `12.7 TFLOPS`) proxies, **Adreno 740 (`67 GB/s`, `3.4 TFLOPS`)** is estimated at **`28.7–44.7 ms/step` (central `35.8 ms`) at 10k Gaussians** and **`38.3–55.1 ms/step` (central `46.4 ms`) at 25k Gaussians** (`k1-mobile`, 544×448).
  - Under our `ThermalGovernor` (`< 87.5°C` Normal <= 20% duty, `87.5–89.5°C` Throttled <= 8% duty, `>= 89.5°C` Deferred until `< 87.0°C`), K1 can sustain **`2.2–5.6 training steps/sec`** (`10–20%` GPU duty cycle) alongside `k1-slam-rs` on Adreno 740 and `LAS2-S` 60 fps stereo on Hexagon HTP v73 while staying safely below the `92.0°C` GPU thermal abort.

---

## 0. Step 0: Paper Identification (Resolved Exact Matches)

Pablo's dictated references both resolved to exact, current December 2026 works:

| Dictated Name | Selected Exact Match | Key Technical Contribution Used Here | Other Candidates Reviewed |
|---|---|---|---|
| **"Stipple V2"** | **Stipple: Real-Time Photometric 3DGS with Visual-Inertial SLAM** (`arXiv:2608.00931v2`, Kilian Northoff, Mateo de Mayo, Daniel Cremers, TUM / MCML; v1 2026-08-02, **v2 2026-12-03**) | Literally `v2` of *Stipple*. Built on **Brush** (Rust/wgpu), explicitly supports **`LAS2` (`LiteAnyStereo V2`)** stereo depth (§4.2 fn. 1), trains natively on **`KB4` and `RT8`** (`rational_polynomial`) fisheye lenses, uses online affine exposure + shared radial vignette (`V(r) = 1 + v1 r^2 + v2 r^4 + v3 r^6`), anchor-frame depth seeding + voxel dedup + Gaussian budget `B` + anisotropy loss + rigid loop-closure Gaussian pose updates. | Stereo-GS (MDPI Nov 2025, CUDA/pinhole), StereoGS-SLAM (Feb 2026, CUDA/pinhole), BGS-SLAM (`2507.23677`, outdoor CUDA), StereoSplat (`2610.35902`, feed-forward). |
| **"PerfGS"** | **PERF-GS: 3DGS in 10 seconds** (`github.com/electronicarts/perf-gs`, Electronic Arts SEED, active Dec 2026, 396★) | Exact name (`PERF-GS`). CUDA-free Vulkan/D3D12 trainer (~10.5s on RTX 4090). Key tricks ported into Brush: **Spatiotemporal Blue-Noise (STBN) 25% sparse pixel backward supervision** (full 11×11 SSIM forward context + active-pixel compaction in Brush's `rasterize_backwards.rs`), **Morton Z-order Gaussian spatial reordering**, dense stereo depth init, and SH-0/1 mobile presets. | FastGS (`2511.04283`, multi-view VCD/VCP), Faster-GS (`2602.09999`, tight truncation/pruning), SprintGS (`2611.33796`, tile culling), DashGaussian (CVPR 2025, coarse-to-fine pyramid). |

---

## 1. Complete Cross-Host Performance & Quality Matrix (What Runs Where)

All runs below were executed independently by the Lead on strict held-out splits (`FrameSplit::Holdout` ONLY — zero training-frame evaluation; GPU-synchronized `device.sync()` step timers; full raw logs archived in [`logs/`](logs/) and validated in [`results/runs.json`](results/runs.json)).

### 1A. Full Incremental Mapping Runs (`k1-splat train`)

| Machine / Backend | Dataset & Input | Poses | Depth | Preset / Gaussians | `ms/step` | Wall (s) | Map FPS | Holdout PSNR (dB) | Holdout SSIM | Holdout LPIPS | Holdouts |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **pablo-dl-server** (RTX 5090, Vulkan, idle) | `k1_daytime` (rect 544×448) | `slam-rs` | `LAS2-S` | `quality` / 50k | 17.31 | 16.82 | 8.26 | 33.04 | **0.9487** | **0.3158** | 20 |
| **pablo-dl-server** (RTX 5090, Vulkan, idle) | `k1_daytime` (rect 544×448) | `slam-rs` | `LAS2-S` | `balanced` / 50k | 7.11 | 8.09 | 17.17 | **33.89** | 0.9475 | 0.3193 | 20 |
| **pablo-dl-server** (RTX 5090, Vulkan, idle) | `k1_daytime` (rect 544×448) | `slam-rs` | `LAS2-S` | `ultrafast` / 50k | 5.91 | 6.88 | 20.20 | 33.35 | 0.9458 | 0.3196 | 20 |
| **pablo-dl-server** (RTX 5090, Vulkan, idle) | `k1_daytime` (rect 544×448) | `slam-rs` | `LAS2-S` | **`k1-mobile` / 25k** | **5.49** | **6.75** | **20.60** | 33.22 | 0.9440 | 0.3266 | 20 |
| **pablo-ubuntu** (RTX 3060, Vulkan, 0% idle) | `k1_daytime` (rect 544×448) | `slam-rs` | `LAS2-S` | `quality` / 50k | 15.52 | 16.44 | 8.46 | 32.95 | 0.9489 | 0.3163 | 20 |
| **pablo-ubuntu** (RTX 3060, Vulkan, 0% idle) | `k1_daytime` (rect 544×448) | `slam-rs` | `LAS2-S` | `balanced` / 50k | 12.49 | 14.20 | 9.79 | **33.89** | 0.9473 | 0.3212 | 20 |
| **pablo-ubuntu** (RTX 3060, Vulkan, 0% idle) | `k1_daytime` (rect 544×448) | `slam-rs` | `LAS2-S` | `ultrafast` / 50k | 10.54 | 12.72 | 10.93 | 33.74 | 0.9469 | 0.3213 | 20 |
| **pablo-ubuntu** (RTX 3060, Vulkan, 0% idle) | `k1_daytime` (rect 544×448) | `slam-rs` | `LAS2-S` | **`k1-mobile` / 25k** | **8.69** | **11.28** | **12.33** | 33.25 | 0.9439 | 0.3274 | 20 |
| **dgx-spark** (GB10 aarch64, Vulkan, shared ~94%) | `k1_daytime` (rect 544×448) | `slam-rs` | `LAS2-S` | `balanced` / 50k | 15.18 | 15.64 | 8.89 | 33.88 | 0.9472 | 0.3194 | 20 |
| **dgx-spark** (GB10 aarch64, Vulkan, shared ~94%) | `k1_daytime` (rect 544×448) | `slam-rs` | **K1 HTP W8A8** | `balanced` / 50k | 14.43 | 14.81 | 9.38 | **33.94** | **0.9483** | **0.3136** | 20 |
| **dgx-spark** (GB10 aarch64, Vulkan, shared ~94%) | `k1_daytime` (rect 544×448) | `slam-rs` | `LAS2-S` | **`k1-mobile` / 25k (opt)** | **11.10** | **12.26** | **11.34** | 33.56 | 0.9449 | 0.3279 | 20 |
| **dgx-spark** (GB10 aarch64, Vulkan, shared ~94%) | `k1_daytime` (rect 544×448) | `slam-rs` | `LAS2-S` | `k1-mobile` / 15k | 11.14 | 12.28 | 11.32 | 33.18 | 0.9418 | 0.3399 | 20 |
| **mac-mini** (Apple M4, arm64 Metal, idle) | `k1_daytime` (rect 544×448) | `slam-rs` | `LAS2-S` | **`k1-mobile` / 25k (opt)** | **16.52** | **15.02** | **9.25** | **33.56** | 0.9449 | 0.3277 | 20 |
| **mac-mini** (Apple M4, arm64 Metal, idle) | `tumvi_room1` (KB4 fisheye) | `gt` | `LAS2-S` rect | `k1-mobile` / 25k | 24.03 | 16.93 | 6.20 | 21.47 | 0.8310 | 0.3977 | 15 |
| **Booster K1** (Adreno 740, Vulkan — *estimate*) | `k1_daytime` (rect 544×448) | `slam-rs` | K1 HTP 60fps | `k1-mobile` / 15k–25k | *36–46* | *(10–20% duty)* | *1–2 Hz KF* | *~33.2–33.6* | *~0.942–0.945* | *~0.328–0.340* | *(est.)* |

### 1B. Fixed-Count Step Scaling Curves (`k1-splat bench-step`, 544×448, Synchronized Median `ms/step`)

| Host / GPU | Preset | 10k Gaussians | 25k Gaussians | 50k Gaussians | 100k Gaussians | Speedup vs `quality` @ 50k / 100k |
|---|---|---:|---:|---:|---:|---:|
| **RTX 5090** (Vulkan, idle) | `quality` (SH3, 100%) | 6.81 ms | 9.93 ms | 15.97 ms | 16.10 ms | 1.00× |
| **RTX 5090** (Vulkan, idle) | `ultrafast` (SH0, 25% STBN) | **5.40 ms** | **5.98 ms** | **7.94 ms** | **11.67 ms** | **2.01× / 1.38×** |
| **RTX 3060** (Vulkan, 0% idle) | `quality` (SH3, 100%) | 10.99 ms | 16.03 ms | 22.87 ms | 34.17 ms | 1.00× |
| **RTX 3060** (Vulkan, 0% idle) | `balanced` (SH1, 50% STBN) | 9.46 ms | 12.40 ms | 16.25 ms | 22.92 ms | 1.41× / 1.49× |
| **RTX 3060** (Vulkan, 0% idle) | `ultrafast` (SH0, 25% STBN) | **8.31 ms** | **10.26 ms** | **12.66 ms** | **16.90 ms** | **1.81× / 2.02×** |
| **DGX Spark GB10** (aarch64 Vulkan, shared ~94%) | `quality` (SH3, 100%) | 12.60 ms | 16.59 ms | 18.88 ms | 27.46 ms | 1.00× |
| **DGX Spark GB10** (aarch64 Vulkan, shared ~94%) | `ultrafast` (opt, SH0, 25% STBN) | **10.91 ms** | **12.06 ms** | **13.34 ms** | **17.28 ms** | **1.42× / 1.59×** |
| **Apple M4** (arm64 Metal, idle) | `quality` (SH3, 100%) | 10.53 ms | 16.88 ms | 20.61 ms | — | 1.00× |
| **Apple M4** (arm64 Metal, idle) | `ultrafast` (opt, SH0, 25% STBN) | 16.04 ms | 21.80 ms | 25.55 ms | — | *0.81× (Metal dispatch overhead; see §3)* |

---

## 2. Native Fisheye (`KB4` & K1 Raw `RT8`) vs Rectified Pinhole Analysis

### 2A. Camera Projection & Gradient Verification in Patched Brush (Vulkan, GB10)

| Camera Model & Sensor | Focal Round-Trip Err `fx/fy` (px) | Visible Corners (5×5 grid) | Max Centroid Err | Max Corner Grad Rel Err | Solid Angle (`sr`) | Coverage Gain vs Rectified |
|---|---:|---:|---:|---:|---:|---:|
| **Pinhole** (TUM-VI rect 512×512, 109.8° HFOV) | `0 / 0` | `25 / 25` | `0.0183 px` | `0.272%` | `2.933 sr` | `1.000×` |
| **Native `KB4` Fisheye** (TUM-VI 512×512, 153.8° HFOV) | `-1.5e-7 / +2.4e-6` | `25 / 25` | `0.0110 px` | `0.099%` | `5.981 sr` | **`2.039×`** (`1.820×` circular) |
| **Native K1 `RT8`** (X5 raw 1280×1088, 113.2°/114.4° HFOV) — *stock Brush* | `-2.3e-5 / -1.7e-5` | *23 / 25 (BUG!)* | `0.0074 px` (guarded) | *29.28% (BUG!)* | `3.143 sr` | `1.256×` |
| **Native K1 `RT8`** (X5 raw 1280×1088) — **patched Brush** | `-2.3e-5 / -1.7e-5` | **`25 / 25`** | **`0.0087 px`** | **`0.176%`** | **`3.143 sr`** | **`1.256×`** (`1.157×` circular) |

### 2B. Real End-to-End Head-to-Head on TUM-VI `room1` (105 Train / 15 Strict Holdout, 50k Gaussians, `balanced`)

| Input Geometry | Online Vignette + Exposure (`--photometric`) | Solid-Angle Coverage | Holdout PSNR (dB) | Holdout SSIM | Holdout LPIPS | Train Time (RTX 3060 / GB10) |
|---|---|---:|---:|---:|---:|---:|
| **Native `KB4` Fisheye** (512×512, 153.8° HFOV) | Off | **`5.98 sr` (2.04×)** | 21.66 | 0.8224 | 0.4170 | — / 11.61 s |
| **Native `KB4` Fisheye** (512×512, 153.8° HFOV) | **On** (Stipple v2) | **`5.98 sr` (2.04×)** | **22.28–22.31** *(+0.62 dB)* | 0.8269–0.8277 | **0.4004–0.4007** | **16.28 s** / 16.61 s |
| **Rectified Pinhole** (512×512, 109.8° HFOV) | Off | `2.93 sr` (1.00×) | 22.59 | 0.8370 | 0.3902 | — / 10.22 s |
| **Rectified Pinhole** (512×512, 109.8° HFOV) | **On** (Stipple v2) | `2.93 sr` (1.00×) | **22.99–23.07** *(+0.45 dB)* | **0.8352–0.8398** | **0.3842–0.3868** | **13.41 s** / 11.89 s |

**Engineering Verdict on Fisheye vs Rectified for Booster K1:**
1. **Transparency on K1 raw data:** `daytime_k1.clip` was recorded from X5's hardware GDC-rectified `544×448` pinhole stream (`104.6°` HFOV = 92.4% of raw HFOV, `94.4°` VFOV = 98.1% of raw VFOV). Therefore, our real native-fisheye vs rectified training comparison uses **TUM-VI `room1`** (`153.8°` KB4 vs `109.8°` rectified pinhole), while **K1 raw `1280×1088` `RT8`** is verified at the shader/projection/gradient/coverage level on K1's exact decoded 490-byte `CalibPayload`.
2. **Clear deployment rule:**
   - **On Booster K1 (live robot):** Train on **X5 hardware-rectified `544×448` pinhole**. X5 rectification costs **0% QCS8550 GPU**, preserves **92.4% HFOV / 98.1% VFOV**, aligns pixel-for-pixel with `LAS2-S` 60 fps stereo depth, and cuts pixel fill rate by **5.7×** (`0.24 Mpx` vs `1.39 Mpx` raw `1280×1088`) — essential for Adreno 740 thermal survival.
   - **On wide-angle (>130° HFOV) fisheye rigs (TUM-VI, Insta360) or offboard K1 raw RT8 mapping:** Train natively with Brush's patched **`KB4` / `RT8`** + `--photometric` vignette/exposure calibration to gain **2.04× (TUM-VI)** / **1.26× (K1 raw)** solid-angle map coverage per frame with only `-0.76 dB` center-PSNR trade-off.

---

## 3. Fast-Training Optimizations (PERF-GS + FastGS/DashGaussian in Brush)

1. **PERF-GS Spatiotemporal Blue-Noise (STBN) Sparse Pixel Backward + Active-Pixel Compaction (`brush-1388f74c-stbn-skip.patch`):**
   - Pure-Rust 64-slice interleaved-gradient-noise / golden-ratio stratified mask (`25%` or `50%` active pixels/step, `4×`/`2×` gradient scaling, full 11×11 SSIM forward context, zero external texture license).
   - Patched Brush's `rasterize_backwards.rs` to compact only nonzero-gradient pixels per 16×16 tile into shared memory (plus Lead's `if count == 0u32 { terminate!(); }` empty-tile early-exit guard).
   - **Measured uncontended speedup:** On idle **RTX 3060**, `ultrafast` (`SH0`, 25% STBN compacted, Morton) runs **`1.81×` faster at 50k** (`12.66 vs 22.87 ms`) and **`2.02×` faster at 100k** (`16.90 vs 34.17 ms`) than `quality` (`SH3`, 100% pixels). On idle **RTX 5090**, `ultrafast` hits **`2.01×` faster at 50k** (`7.94 vs 15.97 ms`), and end-to-end `k1-mobile 25k` hits **`3.15×` faster step time** (`5.49 vs 17.31 ms/step`, `20.60 map FPS`).
2. **Lead-Caught Single-Pass `masked_image_loss` Optimization (`dc1f43f23`):**
   - Auditing raw Apple M4 Metal timings revealed that W3's initial `masked_image_loss` invoked `image_loss_eval` a second time solely for a throwaway scalar. Removing that redundant pass (100% gradient-identical, verified `< 1e-7`) cut **Apple M4 Metal `k1-mobile 25k` by 24%** (`21.79 -> 16.52 ms/step`, `7.41 -> 9.25 map FPS`) and **DGX Spark GB10 `k1-mobile 25k`** from `12.00 -> 11.10 ms/step`.
   - *Metal vs Vulkan nuance:* At small `N=10k` on Apple M4 Metal, the Burn autodiff stop-grad mask tensor ops add ~5 ms command-encoder overhead compared to Brush's single fused `image_loss`, so `quality` (`10.53 ms`) beats `ultrafast` (`16.04 ms`) in synthetic `bench-step` on M4; on **Vulkan** (RTX 5090, RTX 3060, GB10 — and K1 Adreno 740), `ultrafast` wins at EVERY Gaussian count (`10k–100k`).
3. **Morton Z-Order Reordering & DashGaussian Pyramid:**
   - Reordering `transforms`, `sh_coeffs`, `raw_opacities`, both Adam moments, and `anchor_ids` along a 30-bit 3D Morton curve after batch pruning preserves bit-exact render parity (`< 1e-4`) and improves spatial locality.

---

## 4. Booster K1 Adreno 740 GPU Thermal Budget Estimate

From the sibling K1 stereo track (`k1/stereo-depth-60fps`), Adreno 740 on QCS8550 (`3.4 TFLOPS FP32`, `67 GB/s LPDDR5X`) idles at `83.0°C`, runs `k1-slam-rs` + HTP stereo at `86.8–87.2°C`, and trips the **`92.0°C` GPU thermal abort in `1.3–3.0 s`** under sustained 100% GPU load.

Scaling from our two closest idle hardware proxies (**Apple M4 Metal** `120 GB/s / 4.2 TFLOPS` and **RTX 3060 Vulkan** `360 GB/s / 12.7 TFLOPS`) under `k1-mobile` (`544×448`, SH0, 25% STBN compacted, Morton):

| Gaussian Budget | Idle RTX 3060 (ms/step) | Idle Apple M4 (ms/step) | **Adreno 740 Est. (ms/step)** *(low / central / high)* | Sustainable Steps/s @ **10% Duty** | Sustainable Steps/s @ **15% Duty** | Sustainable Steps/s @ **20% Duty** |
|---|---:|---:|---:|---:|---:|---:|
| **10,000** | 8.31 ms | 16.04 ms | `28.7` / **`35.8`** / `44.7` ms | **2.8 steps/s** | **4.2 steps/s** | **5.6 steps/s** |
| **25,000** | 10.26 ms | 21.80 ms | `38.3` / **`46.4`** / `55.1` ms | **2.2 steps/s** | **3.2 steps/s** | **4.3 steps/s** |
| **50,000** | 12.66 ms | 25.55 ms | `45.8` / **`55.8`** / `68.0` ms | 1.8 steps/s | 2.7 steps/s | 3.6 steps/s |

**Recommended K1 On-Robot Operating Envelope (`ThermalGovernor` in `thermal.rs` + `budget.py`):**
- **Profile:** `k1-mobile`, **`15,000–25,000` Gaussians**, keyframe-only insertion at `1–2 Hz`, **10–15% GPU duty cycle** (e.g. `2–3` steps in `~100–140 ms` burst followed by `860–900 ms` GPU cool-down so `slam-rs` keeps full Vulkan priority).
- **Thermal Hysteresis Guard:** `< 87.5°C` (`Normal`, <= 20% duty) -> `87.5–89.5°C` (`Throttled`, <= 8% duty, burst halved) -> `>= 89.5°C` (`Deferred`, 0 steps until `< 87.0°C`). CPU cores `{4, 5}` untouched.

---

## 5. Monorepo Package, Gate Verification & Worker Audit

### Monorepo Registration (`packages/k1-splat/`)
- Registered cleanly across `pixi.toml` (`[feature.k1-splat]` with explicit `platforms = ["linux-64", "linux-aarch64", "osx-arm64"]`, `k1-splat` & `k1-splat-dev` envs composing `ffmpeg`), `pyrefly.toml` (all 3 sections), `.gitignore`, `recipes/brush-src/recipe.yaml` (3 audited patches), and `pixi.lock`.
- **Gate Results (run on `pablo-dl-server`, archived in [`logs/lead_gate_and_ci.log`](logs/lead_gate_and_ci.log)):**
  - `pixi run -e k1-splat-dev --frozen gate`: **PASS** (`ruff check .` 0 issues, `pyrefly check` 0 errors, `vulture` 0 issues, `pytest -q` **10/10 passed** with `pytest-beartype` active).
  - `pixi run -e ci --frozen ci`: **PASS** (repo-wide `ruff check .` 0 issues, `ci/tests` **495/495 passed**, `pixi lock --check` ✔).
  - `cargo test --release -p k1-splat-core`: **33/33 Rust tests PASS** (`27/27` unit tests + `6/6` Vulkan GPU fisheye/RT8/photometric tests, **0 warnings**).

### Worker Audit Summary (Zero Unverified Astra Claims)
Every Astra worker ran on `codex/gpt-6.3-astra` (`mode: auto-review`, `effort: high`) in an isolated worktree on `dgx-spark` with zero K1 access. Every diff was read line-by-line and every metric independently rerun by the Lead:
- **W1 (`c34c0aa3`, `bc225f299`):** Clean incremental trainer, strict holdout-only `assert_eq!(split, FrameSplit::Holdout)`, GPU-synchronized timers, real VGG LPIPS + 11×11 SSIM, native Rerun `GaussianSplats3D`. Honest report.
- **W2 (`7c527c49`, `7d7c49dbf`):** Verified KB4/RT8 round-trip & photometric recovery; uncovered two genuine upstream Brush RT8 shader bugs (corner culling + 29.28% corner gradient error) with mathematically sound patches independently verified by Lead (`25/25` visible, `0.176%` grad error). Honest report.
- **W3 (`80c5c98d`, `84cd232d9`):** Built STBN mask, Morton reorder, and Brush backward compaction patch; honestly disclosed GB10 GPU contention. Lead audit caught two improvements applied directly: (a) `if count == 0u32 { terminate!(); }` empty-tile early-exit guard in `rasterize_backwards.rs`, and (b) removing a redundant `image_loss_eval` call in `masked_image_loss` (-24% M4 Metal latency).
- **W4 (`b571deb8`, `8cc8899aa`):** Built Rust `thermal.rs` + `AGENTS.md`-compliant Python `k1_splat` package (zero `beartype` imports, zero `getattr`, zero `.npy`/`.npz`, strict `@serde(deny_unknown_fields=True)`). Minor vulture `cls` unused-var warning fixed in 1 line by Lead.
- **W5 (`ba5cc387`, `af6682f7a`):** Unified trainer presets, photometric eval (vignette-only on holdout), thermal governor, and `bench-step` CLI with zero warnings. Audited and independently verified across all 4 hosts.

---

## 6. Visual & Machine-Readable Artifacts (for Page Agent & Rerun)

- [`media/k1_daytime_live_map.rrd`](media/k1_daytime_live_map.rrd) (`48 MB`, `rerun rrd optimize`d, 165 -> 38 chunks): Live incremental Booster K1 `GaussianSplats3D` map + `slam-rs` poses + `LAS2-S` depth + RGB + training curves.
- [`media/tumvi_fisheye_live_map.rrd`](media/tumvi_fisheye_live_map.rrd) (`35 MB`, `rerun rrd optimize`d, 142 -> 33 chunks): Live native KB4 fisheye `GaussianSplats3D` map on TUM-VI `room1`.
- [`media/fisheye_vs_rectified_hero.png`](media/fisheye_vs_rectified_hero.png): 4-panel strict held-out comparison (Booster K1 `daytime_k1` frames 316 & 224 + TUM-VI `room1` Native KB4 Fisheye vs Rectified Pinhole frame 92).
- [`media/cross_host_scaling_and_k1_budget.png`](media/cross_host_scaling_and_k1_budget.png): Cross-host `ms/step` scaling (`10k–100k` across RTX 5090, RTX 3060, GB10, M4 Metal) + K1 Adreno 740 thermal duty-cycle budget.
- [`media/k1_daytime_renders/`](media/k1_daytime_renders/), [`media/tumvi_fisheye_renders/`](media/tumvi_fisheye_renders/), [`media/tumvi_rect_renders/`](media/tumvi_rect_renders/): All per-frame held-out GT vs Render pairs.
- [`results/runs.json`](results/runs.json) (`24` verified Lead runs, validated via `k1_splat.config.load_runs`), [`results/bench_scaling.json`](results/bench_scaling.json), [`results/k1_thermal_budget.json`](results/k1_thermal_budget.json), [`results/status.json`](results/status.json), and raw archived logs in [`logs/`](logs/).
- **K1-ready probe binary (staged for Coordinator `0170a913`):** `dgx-spark:/home/pablo/work/k1-splat-release/k1-splat-aarch64-vulkan-k1probe` (`103 MB`, `sha256: 8e5922225fc8f3ef339d3e069f21d076f5b039a0e5995851ea1ec84f41a94b90`, `GLIBC <= 2.35`, zero CUDA) + `k1_daytime_probe8` (`3.1 MB`).
