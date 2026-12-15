# Booster K1 Real-Time Stereo Gaussian Splatting SLAM (Brush + Vulkan) — Report

**Status:** STEP 0 COMPLETE — Papers Identified, Architecture & Dataset Prep Starting (Elapsed: `0h18m / 6h30m`, 2026-12-14 22:40 CST) | **Branch:** `k1/stereo-splat-slam` (local only, no push/PR) | **Lead:** Gemini (overnight)

> **CRITICAL SAFETY CONSTRAINTS:** The Booster K1 robot is **strictly OFF LIMITS** to this track (no SSH, no file copies, no runs; any K1-ready aarch64 Vulkan probe binary is handed to the Coordinator `0170a913` for routing through the K1 owner). Zero code touches robot control, locomotion, ROS topics, or services.

---

## Step 0: Paper Identification (Resolved Exact Matches)

Pablo's dictated references — **"Stipple V2"** and **"PerfGS"** — both resolved to **exact, current 2026 matches** after searching arXiv and GitHub:

### 1. "Stipple V2" → **Stipple: Real-Time Photometric 3DGS with Visual-Inertial SLAM (`arXiv:2608.00931v2`)**

| Candidate | Venue / ID | Fit Assessment |
|---|---|---|
| **Stipple (v2)** *(SELECTED)* | **arXiv:2608.00931v2** (Kilian Northoff, Mateo de Mayo, Daniel Cremers, TUM / MCML; v1 2026-08-02, **v2 2026-12-03**) | **100% exact match.** Literally version `v2` of *Stipple*. Integrates VI-SLAM (Basalt / RootSLAM-style VIO + online PGBA loop closure) directly with **Brush** (Rust + wgpu/CubeCL, GPU-vendor-agnostic). Explicitly supports **LiteAnyStereo V2 (`LAS2`)** and Fast-FoundationStereo as stereo depth sources (§4.2 footnote 1), trains on **raw fisheye** images (`KB4` and `RT8` = 8-coeff `rational_polynomial`, matching K1's raw X5 sensors!), adds online affine exposure + radial vignette calibration, keyframe batching with anchor depth seeding, Gaussian budget `B` (50k–100k), inverse-depth disparity loss $\mathcal{L}_d$, scale anisotropy loss $\mathcal{L}_n$, and rigid loop-closure Gaussian pose updates. |
| Stereo-GS | MDPI Electronics (Nov 2025) | Close conceptual neighbor (online 3DGS from stereo pairs via DROID-SLAM + FoundationStereo), but CUDA/PyTorch pinhole-only, not Brush, not VI-SLAM, not "v2". |
| StereoGS-SLAM | Journal of Imaging (Feb 2026) | Passive stereo 3DGS-SLAM, pinhole CUDA/PyTorch, no Brush or fisheye. |
| BGS-SLAM | arXiv:2507.23677 | Outdoor binocular 3DGS-SLAM for driving scenes, pinhole CUDA/PyTorch. |
| StereoSplat | NeurIPS 2026 / arXiv:2610.35902 | Feed-forward stereo splatting, not online incremental SLAM. |

**Why Stipple v2 is the exact blueprint for K1:**
1. **Brush-native:** Already architected on Brush (our monorepo's pinned `recipes/brush-src` rev `1388f74c` **already includes** `KannalaBrandt4`, `RadialTangential8`, and `ThinPrismFisheye` CubeCL/wgpu shaders!).
2. **Exact K1 sensor geometry:** K1's raw X5 stereo cameras are `1280×1088` `rational_polynomial` (8 distortion coeffs = **`RT8`**), and Stipple v2 natively implements `RT8` and `KB4` with analytic projection Jacobians + Hessians.
3. **Exact stereo depth match:** Stipple v2 explicitly supports `LAS2` (`LiteAnyStereo V2`), which our K1 stereo track (`k1/stereo-depth-60fps`) already runs at **60 fps on the Hexagon HTP v73 NPU** concurrently with `slam-rs` on Adreno 740.
4. **Adaptive GPU budget:** Stipple v2 separates bounded-cost batch bursts (pyramid prep → depth seeding → random prune to budget `B` → post-prune burst → opacity prune) from opportunistic idle refinement, naturally adapting to thermal/compute budgets.

### 2. "PerfGS" → **PERF-GS (`github.com/electronicarts/perf-gs`, Electronic Arts SEED)**

| Candidate | Venue / Repo | Fit Assessment |
|---|---|---|
| **PERF-GS** *(SELECTED)* | **EA SEED** (`github.com/electronicarts/perf-gs`, active Dec 2026, 396★) | **100% exact match.** Exact name ("PERF-GS: 3DGS in 10 seconds"). CUDA-free, PyTorch-free cross-vendor Vulkan/D3D12 3DGS trainer (SlangPy) running on NVIDIA, AMD, and Apple Silicon. Trains Mip-NeRF 360 in **10.51 s** (*Ultrafast*, 27.13 dB) and **15.91 s** (*Balanced*, 27.40 dB, 2.81 GiB VRAM) on RTX 4090 — 10× faster than FastGS-Big. |
| FastGS | CVPR 2026 Highlight (arXiv:2511.04283) | Complementary algorithmic ideas: multi-view consistent densification (VCD) & pruning (VCP) (~100 s on 3DGS benchmarks). |
| Faster-GS | CVPR 2026 (arXiv:2602.09999) | Complementary kernel/math ideas: opacity-aware tighter Gaussian truncation, two-stage radix sort, numerical stability (~4–5× speedup, -30% VRAM). |
| SprintGS | Late 2026 (arXiv:2611.33796) | Complementary kernel ideas: scheduled tile culling, convergence-aware pruning, fused loss (~2.15× faster than FastGS). |
| DashGaussian | CVPR 2025 Highlight | Complementary scheduling idea: joint coarse-to-fine resolution + primitive growth scheduling. |

**PERF-GS & Fast-3DGS tricks we will bring into Brush (Rust + wgpu/CubeCL):**
1. **Spatiotemporal Blue-Noise (STBN) sparse pixel backward supervision** (PERF-GS *Ultrafast*): full forward pass (preserving 11×11 SSIM neighborhood context) + 25%–50% sparse pixel backward gradient mask scaled by `1/p`, implemented via a deterministic pure-Rust blue-noise / R2 mask (no proprietary external asset).
2. **Morton Z-order spatial Gaussian reordering** (PERF-GS): reorder splat tensors along a 3D Morton curve after seeding/refinement for spatial cache locality in projection and tile binning.
3. **Dense stereo depth seeding + high-signal initialization** (Stipple v2 + PERF-GS): bypass slow SfM-sparse densification warm-up by back-projecting metric `LAS2-S` depth directly into 3D Gaussians gated by render error + CPU voxel occupancy hash.
4. **Coarse-to-fine pyramid scheduling + SH degree 0/1 mode + tight Gaussian budget** (Stipple v2 + DashGaussian + Faster-GS): drastically cut bandwidth and fragment work per step for Adreno 740 thermal compliance.

---

## Initial Monorepo Discovery (Reused Assets)

- **Pinned Brush (`recipes/brush-src`, rev `1388f74c`):** Already includes `brush-render` (forward + `bwd`), `brush-train`, `brush-loss`, `brush-process`, AND native CubeCL/wgpu `Pinhole`, `KannalaBrandt4`, `RadialTangential8`, and `ThinPrismFisheye` camera models! Note: Brush's `RadialTangential8Params` field order is `{k1, k2, k3, k4, k5, k6, p1, p2}`, whereas OpenCV / K1 X5 `CalibPayload` stores `[k1, k2, p1, p2, k3, k4, k5, k6]` — we will map explicitly and unit-test against OpenCV/slam-rs projection.
- **Existing Rerun + Brush integration (`packages/gsplat-rust-renderer`):** Already implements `gsplat-train` with native Rerun `GaussianSplats3D` logging and `gsplat-cli` evaluation tools.
- **K1 Stereo & VIO Inputs (`k1/stereo-depth-60fps`, read-only):**
  - `/mnt/nas/ssd-8tb/datasets/k1-slam-clips/daytime_k1.clip` (668 frames, 544×448 X5 rectified stereo + IMU, mounted on both `pablo-dl-server` and `dgx-spark`).
  - `/home/pablo/work/k1-stereo/daytime_vio.rrd` (`slam-rs` VIO poses + 3D landmarks on `daytime_k1.clip`).
  - K1 `LAS2-S` 60 fps stereo depth model & HTP dumps in `/home/pablo/work/k1-stereo/` + decoded 490-byte X5 calibration (`raw 1280×1088 RT8 113.22° HFOV` vs `rectified 544×448 pinhole 104.59° HFOV`, `B = 69.8242 mm`, `f = 207.543 px`).
- **Real Fisheye Dataset on Disk:** `/home/pablo/data/tumvi-rrd/base/tum-vi__room1.rrd` (TUM-VI `room1`, native KB4 fisheye stereo + IMU — one of Stipple v2's benchmark sequences!) for real native-fisheye vs rectified-pinhole held-out comparison alongside K1 RT8 geometry.

---

## Planned Results Tables (Updated Hourly)

*Benchmarks and quality metrics (held-out frames only — never training frames) will populate here as each milestone completes.*

### Fisheye vs Rectified Pinhole Comparison
*(Pending W1/W2 verification runs)*

### Cross-Host Portability & K1 Thermal Budget Matrix
*(Pending W3/W4 verification runs across RTX 5090, RTX 3060, DGX Spark GB10, Mac mini M4, and K1 Adreno 740 estimate)*
