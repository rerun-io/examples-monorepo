# K1 Real-Time Stereo Gaussian Splatting SLAM — Final Report

**Branch:** `k1/stereo-splat-slam` (local commits only; zero pushes, zero PRs, zero upstream issues)
**Package:** `packages/k1-splat/` (`k1-splat-core`, `k1-splat-cli`, standalone `k1-splat-probe`, `k1_splat` offline Python tooling) + 3 audited patches in `recipes/brush-src/patches/` + staged Brush `94ee1d8f` patches in `packages/k1-splat/patches-94ee1d8f/`
**Safety Audit:** Booster K1 was **100% OFF LIMITS** (zero SSH, zero copies, zero runs; K1 hung at 22:48 under a separate stereo run and cannot be power-cycled tonight — our minimal `7.23 MiB` aarch64 Vulkan probe is staged on `dgx-spark` for tomorrow). Zero robot control or ROS code. **All runtime code is pure Rust** (Brush/wgpu/CubeCL, `slam-rs` pose ingest, pure-Rust SOG v2 Rerun SDK; zero Python, zero PyTorch, zero CUDA in runtime).

---

## 1. Executive Summary & Cross-Host Matrix ("What Runs Where")

We built a pure-Rust, zero-CUDA real-time stereo Gaussian splatting SLAM mapper (`packages/k1-splat/`) on **Brush (Rust + wgpu/CubeCL)** driven by **`slam-rs` VIO poses** and **K1 `LAS2-S` metric stereo depth**, verified across **five distinct GPU architectures** (NVIDIA RTX 5090, GTX 1080 Ti, RTX 3060, Apple M4 Metal, and NVIDIA DGX Spark GB10 aarch64 Vulkan) plus a proxy-calibrated thermal budget and **`7.58 MB` (`7.23 MiB`)** probe binary for the **Booster K1 Adreno 740**.

### 1.1 True Live Camera-Rate Streaming (`k1-splat live`, Stipple §4.1 Real-Time Protocol)
Frames arrive asynchronously at real capture pace (`15 Hz` or `30 Hz`) from a capture thread while the Brush trainer runs continuously in the background (waiting-pool batching + idle refinement). **Zero post-sequence training** is allowed at stream cutoff; all quality metrics are evaluated strictly on the **20 held-out frames** of `k1_daytime` (`544×448` X5 rectified, `slam-rs` VIO poses, `LAS2-S` depth).

| Machine (Idle GPU) | Backend | Stream Rate & Preset | Budget | Sustained Steps/s | Mean GPU ms/step | Keyframe Latency Median / p95 (ms) | Held-Out PSNR @ Cutoff (Peak) | SSIM | LPIPS ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **RTX 5090** (`pablo-dl-server`) | Vulkan | `15 Hz` `k1-mobile` | 25k | **258.5** | **2.60** | **243 / 354** | `30.99` (**33.67**) dB | `0.9322` (`0.9477`) | `0.3234` |
| **RTX 5090** (`pablo-dl-server`) | Vulkan | `30 Hz` `k1-mobile` | 25k | **200.9** | **2.73** | **220 / 419** | `31.04` (**33.44**) dB | `0.9315` (`0.9450`) | `0.3345` |
| **RTX 5090** (`pablo-dl-server`) | Vulkan | `15 Hz` `balanced` | 50k | **138.4** | **4.82** | **305 / 505** | **33.83** (**33.83**) dB | **0.9482** | **0.3134** |
| **RTX 5090** (`pablo-dl-server`) | Vulkan | `30 Hz` `balanced` | 50k | **99.1** | **5.92** | **415 / 826** | **32.61** (`32.61`) dB | `0.9443` | `0.3278` |
| **GTX 1080 Ti** (`pablo-alienware`) | Vulkan | `15 Hz` `k1-mobile` | 25k | **92.8** | **6.40** | **429 / 2378*** | **33.03** (`33.03`) dB | `0.9427` | `0.3304` |
| **GTX 1080 Ti** (`pablo-alienware`) | Vulkan | `30 Hz` `k1-mobile` | 25k | **117.4** | **4.13** | **389 / 556** | **33.25** (`33.25`) dB | `0.9434` | `0.3310` |
| **GTX 1080 Ti** (`pablo-alienware`) | Vulkan | `15 Hz` `balanced` | 50k | **94.5** | **6.42** | **457 / 694** | **32.68** (`32.95`) dB | `0.9466` | `0.3226` |
| **RTX 3060** (`pablo-ubuntu`) | Vulkan | `15 Hz` `k1-mobile` | 25k | **65.9** | **8.33** | **666 / 1068** | **32.52** (`32.57`) dB | `0.9408` | `0.3326` |
| **RTX 3060** (`pablo-ubuntu`) | Vulkan | `30 Hz` `k1-mobile` | 25k | **68.3** | **7.51** | **633 / 955** | **31.68** (`32.14`) dB | `0.9350` | `0.3479` |
| **RTX 3060** (`pablo-ubuntu`) | Vulkan | `15 Hz` `balanced` | 50k | **58.6** | **10.87** | **726 / 1188** | **33.31** (`33.31`) dB | `0.9448` | `0.3223` |
| **Apple M4** (`mac-mini`) | Metal (wgpu) | `15 Hz` `k1-mobile` | 25k | **43.7** | **17.69** | **875 / 1343** | **32.60** (`32.60`) dB | `0.9393` | `0.3383` |
| **Apple M4** (`mac-mini`) | Metal (wgpu) | `30 Hz` `k1-mobile` | 25k | **44.9** | **17.11** | **758 / 1357** | `29.77` (`31.55`) dB | `0.9134` | `0.3694` |
| **Apple M4** (`mac-mini`) | Metal (wgpu) | `15 Hz` `balanced` | 50k | **38.9** | **20.29** | **899 / 1603** | `30.75` (`32.99`) dB | `0.9371` | `0.3378` |
| **Booster K1 Adreno 740** *(est.)* | aarch64 Vulkan | Keyframe-only `k1-mobile` (no pyr) | 10k–25k | **1.1–4.3** *(5–15% duty)* | **34.5–46.4** *(est.)* | **~2.5–5.0 s** *(batch)* | ~32.5–33.5 dB *(steady)* | ~0.93–0.94 | — |

*\*GTX 1080 Ti `15 Hz k1-mobile` p95 reflects cold first-batch pipeline compilation (`warmup_secs=4.60 s`); warm `30 Hz` p95 drops to `556 ms`. Why some fast-GPU `k1-mobile` runs dip `~1–2 dB` right at cutoff vs peak: when stream cutoff lands immediately after a fresh batch seed+prune before its post-prune settling steps finish, Stipple's zero-post-training cutoff freezes that mid-burst snapshot.*

![Live camera-rate curves, throughput/latency, and SOG compression across 4 idle GPUs](media/live_streaming_curves_4hosts.png)

### 1.2 Offline-Incremental Reference Runs (`k1-splat train`, Fixed 139-Frame / 750-Step Sequence)
Clearly labeled separately from live mode above (all 139 frames processed in deterministic batches through 750 steps; `dgx-spark` rows explicitly tagged **shared GPU** because K1 stereo distillation held ~87–94% GPU utilization):

| Machine | GPU State | Backend | Preset / Budget | Depth | Train ms/step | Train Wall (s) | Map FPS | Holdout PSNR | SSIM | LPIPS ↓ |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| **RTX 5090** | Idle | Vulkan | `balanced` 50k | `LAS2-S` FP32 | `7.11` | `8.09` | `17.17` | **33.89 dB** | `0.9475` | `0.3193` |
| **RTX 5090** | Idle | Vulkan | `k1-mobile` 25k | `LAS2-S` FP32 | `5.49` | `6.75` | `20.60` | `33.22 dB` | `0.9427` | `0.3292` |
| **GTX 1080 Ti** | Idle | Vulkan (Brush `1388`) | `balanced` 50k | `LAS2-S` FP32 | `6.81` | `8.84` | `15.73` | `33.86 dB` | `0.9473` | `0.3188` |
| **GTX 1080 Ti** | Idle | Vulkan (Brush `94ee`) | `balanced` 50k | `LAS2-S` FP32 | **6.31** | **8.44** | **16.48** | **33.88 dB** | `0.9474` | `0.3187` |
| **GTX 1080 Ti** | Idle | Vulkan (Brush `94ee`) | `k1-mobile` 25k | `LAS2-S` FP32 | **4.47** | **6.75** | **20.59** | `33.56 dB` | `0.9448` | `0.3264` |
| **RTX 3060** | Idle | Vulkan | `balanced` 50k | `LAS2-S` FP32 | `12.49` | `14.20` | `9.79` | **33.89 dB** | `0.9478` | `0.3196` |
| **RTX 3060** | Idle | Vulkan | `k1-mobile` 25k | `LAS2-S` FP32 | `8.69` | `11.28` | `12.33` | `33.25 dB` | `0.9428` | `0.3296` |
| **Apple M4** | Idle | Metal (wgpu) | `k1-mobile` 25k | `LAS2-S` FP32 | `16.52` | `15.02` | `9.25` | `33.56 dB` | `0.9449` | `0.3271` |
| **DGX Spark GB10** | **Shared GPU (~94%)** | aarch64 Vulkan | `balanced` 50k | **Real K1 HTP W8A8** | `15.77` | `17.36` | `8.01` | **33.94 dB** | **0.9483** | **0.3136** |
| **DGX Spark GB10** | **Shared GPU (~94%)** | aarch64 Vulkan | `k1-mobile` 25k | `LAS2-S` FP32 | `11.10` | `12.26` | `11.34` | `33.56 dB` | `0.9449` | `0.3270` |

> **Key Hardware Finding:** Because 3DGS Vulkan tile rasterization + backward accumulation is **memory-bandwidth bound**, the idle **GTX 1080 Ti (484 GB/s GDDR5X)** runs **`1.35–1.9×` faster per step** than the **RTX 3060 (360 GB/s GDDR6)** (`4.47–6.81 ms` vs `8.69–12.49 ms`). This directly informs our bandwidth-dominant Adreno 740 (`67 GB/s`) K1 budget model in §7.

---

## 2. Paper Digests & Stack Mapping

### 2.1 Stipple (`arXiv:2608.00931v2`) — Full Paper Digest & Deviations
- **Citation:** Kilian Northoff, Mateo de Mayo, Daniel Cremers (TUM / MCML), *"Stipple: Real-Time Photometric 3DGS with Visual-Inertial SLAM"*, `arXiv:2608.00931v2` (v2 revised `2026-12-03`). Explicitly cites and supports **`LAS2` (`LiteAnyStereo V2`, `arXiv:2606.24457`)** in §4.2 fn. 1 — matching Pablo's "Stipple V2" reference (Stipple v2 + LAS2 stereo depth). No public code release was linked on arXiv as of 2026-12-14.
- **Method Summary (§3.1–§3.5):**
  - **Two parallel loops:** A low-latency CPU VI-SLAM tracker (`RootSLAM`: VIO `< 10 ms/frame` + online Pose-Graph Bundle Adjustment `PGBA` + motion-blur IMU filter + landmark covisibility graph) drives a GPU **Brush** splatter (`wgpu`, vendor-agnostic).
  - **Batch selection (§3.2):** Arriving keyframes enter a waiting pool; a batch fires when `>= 10` keyframes wait or `5 s` elapses. Greedily picks `5` farthest-spaced **anchor frames** (for stereo depth seeding) plus non-anchor supervision frames whose landmark covisibility `s_k = max_{a in A} |M_k ∩ M_a| / |M_k| >= 0.5`.
  - **Batch processing (§3.3):** (1) Image-pyramid preparatory burst (`{0.25, 0.5, 0.75}`, 15 steps/level) to photometrically align existing splats & repair loop-closure seams; (2) On-the-Fly NVS render-error probability map -> dense stereo depth seeding (initial opacity `0.5`); (3) Post-seed burst (20 steps/anchor); (4) Fixed Gaussian budget `B` (`50k` room-scale, `100k` large scenes; seeding allows `<= 5%` overshoot followed by random prune back to `B`); (5) Post-prune burst over all training views + transparency prune + Brush densification.
  - **Map maintenance (§3.4):** Every Gaussian tracks its anchor ID; loop-closure / PGBA pose updates rigidly transform Gaussians via `T_a^new (T_a^old)^-1`. Between batches, the trainer runs continuous full-res **idle training** so faster GPUs automatically yield higher quality.
  - **Sensor-aware optimization (§3.5):** Raw `KB4` & `RT8` fisheye projection in Brush + online shared radial vignette `V(x) = 1 + sum_{j=1..3} v_j r^(2j)` + per-frame affine exposure `I_hat_i(x) = exp(a_i) V(x) I_tilde_i(x) + b_i` with Huber mean regularizer `L_exp = H(mean(a)) + H(mean(b))`, disparity/depth loss `L_d` (`lambda_d=0.5`), and scale anisotropy loss `L_n` (`lambda_n=1e-5`).
  - **Published Benchmarks (RTX 5060 Ti, Table 2 & Table 10):** `+7.20 dB` over Photo-SLAM/CaRtGS/AERGS-SLAM; `54%` better EuRoC mesh accuracy; `24.82 dB` on TUM-VI `TR` (`100k` budget, `4.54 ms/step`, `4,882` steps in `146.2 s`, VIO `4.72 ms`, FFS stereo `54.6 ms/anchor`, PGBA `409 ms`). Limits: assumes static scenes, monochrome tracking cameras, and fixed global budget `B`.

#### Mapping Stipple onto Our Stack & Deviations

| Stipple Component | Our Monorepo Stack (`packages/k1-splat`) | Deviations & Why |
|---|---|---|
| VI-SLAM tracker (RootSLAM VIO + PGBA) | `slam-rs` VI-SLAM poses & keyframes (`k1-slam-rs` on Adreno 740 + big cores 3,6,7) | Replay/stream poses from `slam-rs` `.rrd`/manifest; `apply_anchor_pose_update` implemented & unit-tested for rigid `T_new T_old^-1` loop closures. Covisibility graph falls back to spatial keyframe spacing (`anchors_span_batch`) until `slam-rs` exports per-keyframe landmark IDs. |
| Stereo depth (FFS / LAS2 on GPU) | **`LAS2-S` 544×448 W8A8 on Hexagon HTP v73 NPU** (`k1_stereo_qnn`, 60 fps, **0% GPU load**) | Huge advantage on K1: offloading stereo depth to the Hexagon NPU saves `~55 ms/anchor` of GPU budget and avoids the Adreno 92 °C thermal abort. |
| Brush GPU trainer (`wgpu`/CubeCL) | Patched `recipes/brush-src` (`1388f74c` + RT8 fixes + STBN compaction; `94ee1d8f` staged) | Brush keeps `AdamScaled` private, so we use Burn `Adam` with per-component LRs preserving moments across append/prune/Morton reorder. Added PERF-GS fast-training stack & real-K1 GPU thermal governor. |
| Fisheye `KB4`/`RT8` + Vignette/Exposure | `camera.rs` + `photometric.rs` + 2 upstream Brush `RT8` shader bugfixes | Fixed upstream Brush `RT8` corner culling (`25/25` corners) and `29.28%` corner gradient bug (`-> 0.176%`). For K1 live mode, default to X5 hardware-rectified `544×448` (`92.4%` HFOV at 0 QCS8550 cost, `5.7×` fewer px); keep native `KB4`/`RT8` + photometric for >130° fisheye rigs. |
| Batch size & pyramid schedule | Smaller live batches (`min=4`, `max_wait=500 ms`, `4` anchors) + **optional pyramid (off recommended on 544×448)** | Our ablation (§4) proved `0.5×` pyramid (`272×224`) hurts already-compact `544×448` K1 frames (`-1.4 dB` peak, `1.8×` slower to 33 dB). Disabling pyramid on 544×448 yields faster convergence and higher PSNR. |
| Visualization & Export | **Canonical Viewer (`rerun-canonical`) + Pure-Rust `SogSplats3D` timeline** | Compresses live growing map `2.18×` (`107.8 -> 49.4 MB`) and final 50k map `4.21×` (`3.28 -> 0.78 MB`) with `5.3 ms` subgroup compute decode in `rerun-canonical`. |

### 2.2 PERF-GS (`electronicarts/perf-gs`) — Ported vs. Unported Inventory
**Citation:** Stefano Scolari (2026), *PERF-GS: 3DGS in 10 seconds* (`github.com/electronicarts/perf-gs`, Electronic Arts SEED, BSD-3, Python + Slang on Vulkan/D3D12, zero CUDA/PyTorch).

| PERF-GS Technique | Ported to Brush/wgpu (`k1-splat`)? | Result / Why Not Ported |
|---|---|---|
| **STBN 25% Sparse Pixel Backward Supervision** (`stbn.slang`, `ssim_loss.slang`) | **YES — Ported** (`fast_train.rs` + `brush-1388f74c-stbn-skip.patch`) | Pure-Rust 64-slice low-discrepancy mask (avoids NVIDIA non-commercial STBN texture license) + single-pass 11×11 SSIM context + compacted nonzero-grad rasterizer backward with `count == 0` tile early-exit. Cuts `ms/step` by **`-19.2%`** (1080 Ti) / **`-18.6%`** (3060) alone, **`-31.4%`** combined with SH0+Morton! |
| **Morton Z-Order Splat Reordering** (`morton_sort.slang`) | **YES — Ported** (`fast_train.rs` + `incremental.rs` + `sog.rs`) | Reorders splats, Adam moments, and anchor IDs in lockstep after budget prune (and before SOG WebP packing). Cuts `ms/step` by **`-3.7%`** and `t@33 dB` by **`-6.7%`** on both 1080 Ti and 3060 at zero quality loss. |
| **SH Degree Reduction** (`SH2` in PerfGS; `SH1`/`SH0` for mobile/monochrome) | **YES — Ported** (`--sh-degree 0\|1\|2\|3`) | Largest time-to-PSNR win on monochrome K1: `SH0` cuts `ms/step` by **`-16.1%`** (1080 Ti) / **`-10.7%`** (3060) and slashes **`t@33 dB` by `-25.6%`** while raising peak PSNR (`33.78–33.88 dB`). |
| **SnugBox + AccuTile Tight Tile Intersection Culling** (`snugbox.slang`, `accutile.slang`) | **EVALUATED via Upstream Brush `94ee1d8f` (#512)** | Rebased all 4 patches onto `94ee1d8f` in `packages/k1-splat/patches-94ee1d8f/`. Measured **`-7.5%`** `ms/step` (`6.81 -> 6.31 ms`) & `-27.4%` total wall on idle GTX 1080 Ti `balanced 50k` (§3.2). |
| **Budget-Bounded Opacity/Scale Pruning** (`removal_cost.slang`, `build_prune_mask.slang`) | **YES — Ported** (`fast_train.rs::prune_indices`) | Preserves off-screen splats, removes faint/oversized splats under budget `B`; adds small CPU/sync overhead when run too frequently on tiny 25k budgets (worth enabling at larger budgets / long trajectories). |
| **Checkpointed 32-Splat Wave-Register Per-Splat Backward** (`backward_persplat.slang`, `checkpoint.slang`) | **NO — Deferred** | Requires rewriting Brush's CubeCL pixel-centric backward rasterizer into a wave-register per-splat checkpointed pass using subgroup shuffles; heavy CubeCL surgery with non-uniform subgroup width quirks on Adreno 740 & WebGPU. Highest-leverage future kernel speedup (`~1.5–2×`). |
| **64-bit Integer / 32-bit Fixed-Point Gradient Atomics** (`fixed_point.slang`) | **NO — Deferred** | CubeCL/Burn exposes `f32` atomics/workgroup reductions natively across Vulkan & Metal; MoltenVK/Adreno lacks 64-bit buffer atomics and fixed-point scaling requires custom backward kernel rewrite. |
| **Structure-Tensor Anisotropic Splitting & Family Ranking** (`score_structure_aware.slang`, `rank_families.slang`) | **NO — Not Needed for Stereo SLAM** | In Stipple SLAM, **dense `LAS2-S` metric stereo depth** seeds surfaces directly every batch, replacing SfM-only cloning/splitting as the primary geometry driver. |
| **Streamed Host-RAM Photo Cache & Custom VRAM Arena / FP16 Adam** (`arena.py`, `adam_precision.slang`) | **NO — Not Bottleneck at K1 Budgets** | PERF-GS targets 2–4M splat Mip-NeRF 360 scenes (2.8–5.3 GB VRAM). Our K1 mobile budgets (`15k–50k` splats) occupy `< 60 MB` of splat+Adam state, fitting trivially in unified LPDDR5. |

---

## 3. Monorepo Reuse & Upstream Brush `94ee1d8f` Evaluation

### 3.1 Reuse of `packages/gsplat-rust-renderer` & `packages/canonical-viewer`
- **`recipes/brush-src`:** `packages/k1-splat` shares the exact pinned `recipes/brush-src` (`1388f74c`) with `packages/gsplat-rust-renderer` (`gsplat-train`, `gsplat-core`, `gsplat-cli`, `gsplat-viewer`). Our three additive patches fix `RT8` fisheye projection/gradients and add zero-grad STBN compaction (a no-op when pixel gradients are dense), keeping `gsplat-rust-renderer` 100% untouched and compatible.
- **`SogSplats3D` Canonical Viewer Contract:** `packages/k1-splat/crates/k1-splat-core/src/sog.rs` implements a pure-Rust PlayCanvas SOG v2 encoder (zero new crate dependencies — reuses `image`'s lossless VP8L `WebPEncoder`) matching `packages/gsplat-rust-renderer/crates/gsplat-core/src/sog.rs` and `gsplat-viewer/src/sog.rs` byte-for-byte.

### 3.2 Upstream Brush `1388f74c` vs. `94ee1d8f` (Idle GTX 1080 Ti Vulkan)
Upstream `ArthurBrussee/brush` `main` is 6 commits ahead of `1388f74c`. Commit `94ee1d8f` (2026-11-22, immediately before `d43bd1e6`'s Rust 1.100 bump) adds **`#512 SnugBox + AccuTile` tile intersection culling** and **`#565 native CubeCL Metal for macOS`**. Because `94ee1d8f` bumps Burn to `0.23.0-pre.2` and CubeCL to `brush/fixes-68fff47` (diverging from `packages/gsplat-rust-renderer`'s locked `faec3983`/`46752244`), we verified all 4 rebased patches in `packages/k1-splat/patches-94ee1d8f/` (`37/37` tests PASS on GTX 1080 Ti) and benchmarked exact before/after on idle GTX 1080 Ti:

| Benchmark (`k1_daytime`, Idle GTX 1080 Ti Vulkan) | Brush `1388f74c` | Brush `94ee1d8f` | Δ Speed / Quality |
|---|---:|---:|---:|
| `bench-step` `balanced` 10k / 25k / 50k (`ms/step`) | `5.40 / 6.62 / 8.59` | **`4.82 / 6.34 / 8.37`** | **`-10.7% / -4.1% / -2.6%`** |
| `bench-step` `ultrafast` 10k / 25k / 50k (`ms/step`) | `4.24 / 5.29 / 6.60` | `4.13 / 5.09 / 6.62` | `-2.7% / -3.8% / +0.4%` |
| `bench-step` `k1-mobile` 50k (`ms/step`) | `6.54` | **`6.34`** | **`-3.2%`** |
| End-to-end `balanced` 50k (139 frames, 750 steps) | `6.81 ms/step` · `8.84 s` train · `62.69 s` total · `33.86 dB` | **`6.31 ms/step` · `8.44 s` train · `45.52 s` total · `33.88 dB`** | **`-7.5%` step · `-27.4%` total wall · `+0.02 dB`** |
| End-to-end `k1-mobile` 25k (139 frames, 750 steps) | `4.65 ms/step` · `6.90 s` train · `55.88 s` total · `33.56 dB` | **`4.47 ms/step` · `6.75 s` train · `41.66 s` total · `33.56 dB`** | **`-3.8%` step · `-25.4%` total wall · parity** |

**Decision:** Keep `recipes/brush-src` at `1388f74c` on this branch so `packages/gsplat-rust-renderer` stays lock-compatible, and ship ready-to-apply `packages/k1-splat/patches-94ee1d8f/` for a coordinated monorepo `brush-src` + `gsplat-rust-renderer` bump (which will also unlock `#565` native CubeCL Metal on macOS).

---

## 4. Controlled PERF-GS Ablation: Time-to-Target Held-Out PSNR (Idle GTX 1080 Ti & RTX 3060)

Every row below runs on the **exact same `k1_daytime` frames**, fixed **`25,000` Gaussian budget**, **`600` training steps**, and **20 strict holdout frames** evaluated every 50 steps (with evaluation time paused and excluded from `train_elapsed_s` and `train_wall_s`).

| Variant (Single-Trick & Combined Ablation) | SH | STBN | Mort | Pyr | Prune | **1080 Ti `ms/step`** | **1080 Ti `t@30 / 32 / 33 dB`** | **1080 Ti Peak** | **3060 `ms/step`** | **3060 `t@30 / 32 / 33 dB`** | **3060 Peak** |
|---|---:|---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|
| `baseline_sh3_dense` *(reference)* | 3 | 100% | ✗ | ✗ | ✗ | `6.78` | `2.05 / 2.78 / 3.12 s` | `33.56 dB` | `11.40` | `3.33 / 4.50 / 5.05 s` | `33.47 dB` |
| `sh1_dense` *(SH3 → SH1)* | 1 | 100% | ✗ | ✗ | ✗ | `5.81` (`-14.3%`) | `1.69 / 2.35 / 2.35 s` | **`33.80 dB`** | `10.40` (`-8.8%`) | `2.78 / 3.89 / 3.89 s` | `33.79 dB` |
| `sh0_dense` *(SH3 → SH0)* | 0 | 100% | ✗ | ✗ | ✗ | `5.69` (`-16.1%`) | `1.66 / 1.98 / 2.32 s` | `33.78 dB` | `10.18` (`-10.7%`) | `2.77 / 3.29 / 3.88 s` | **`33.88 dB`** |
| `morton_only` *(Morton Z-order)* | 3 | 100% | ✓ | ✗ | ✗ | `6.53` (`-3.7%`) | `1.84 / 2.57 / 2.91 s` | `33.45 dB` | `10.98` (`-3.7%`) | `2.98 / 4.14 / 4.69 s` | `33.54 dB` |
| `pyramid_only` *(0.5× coarse-to-fine)* | 3 | 100% | ✗ | ✓ | ✗ | `6.53` (`-3.7%`) | `1.92 / 3.47 / —` | `32.16 dB` | `11.13` (`-2.4%`) | `3.69 / 5.60 / —` | `32.13 dB` |
| `stbn25_only` *(STBN 25% + compact)* | 3 | 25% | ✗ | ✗ | ✗ | `5.48` (`-19.2%`) | `1.67 / 2.29 / —` | `32.73 dB` | `9.28` (`-18.6%`) | `2.64 / 3.63 / —` | `32.76 dB` |
| `prune_only` *(opacity+scale prune)* | 3 | 100% | ✗ | ✗ | ✓ | `6.49` (`-4.3%`) | `1.95 / 3.47 / 3.47 s` | `33.61 dB` | `10.94` (`-4.0%`) | `3.12 / 5.42 / 5.42 s` | `33.62 dB` |
| `combined_balanced` *(w/ pyr)* | 1 | 50% | ✓ | ✓ | ✗ | `4.98` (`-26.5%`) | `1.82 / 3.63 / —` | `32.88 dB` | `9.44` (`-17.2%`) | `2.95 / 5.92 / —` | `32.88 dB` |
| `combined_k1_mobile` *(w/ pyr)* | 0 | 25% | ✓ | ✓ | ✓ | **`4.55`** (`-32.9%`) | `1.78 / 3.47 / 4.22 s` | `33.16 dB` | **`8.60`** (`-24.6%`) | `2.87 / 5.66 / 6.97 s` | `33.11 dB` |
| **`sh0_morton_dense` *(no pyr — WINNER quality/t@33)*** | **0** | **100%** | **✓** | **✗** | **✗** | **`5.45` (`-19.6%`)** | **`1.67 / 1.97 / 2.29 s`** | **`33.80 dB`** | **`10.22` (`-10.4%`)** | **`2.81 / 3.35 / 3.91 s`** | **`33.75 dB`** |
| **`sh0_morton_stbn25` *(no pyr — WINNER K1 speed/t@30)*** | **0** | **25%** | **✓** | **✗** | **✗** | **`4.65` (`-31.4%`)** | **`1.54 / 2.08 / 2.34 s`** | **`33.48 dB`** | **`8.75` (`-23.2%`)** | **`2.56 / 3.53 / 3.96 s`** | **`33.49 dB`** |

**Critical Takeaway (only visible from time-to-target-PSNR!):**
1. **`0.5×` coarse-to-fine pyramid (`272×224`) hurts already-compact `544×448` K1 SLAM**, slowing `t@33 dB` by **`1.80×`** on GTX 1080 Ti (`4.22 s` vs `2.34 s`) and **`1.76×`** on RTX 3060 (`6.97 s` vs `3.96 s`).
2. Removing the pyramid on **`sh0_morton_stbn25`** delivers **both** **`-31.4%` (`1080 Ti`) / `-23.2%` (`3060`) lower per-step GPU cost** AND **`-25.0%` (`1080 Ti`: `2.34 vs 3.12 s`) / `-21.6%` (`3060`: `3.96 vs 5.05 s`) faster wall-clock time to `33.0 dB` held-out PSNR**! For offline/desktop monochrome runs without strict thermal limits, **`sh0_morton_dense`** hits `33.0 dB` in **`2.29 s` (`-26.6%`)** and peaks at **`33.80 dB`**.

![PERF-GS time-to-32dB ablation on idle 1080 Ti & 3060 and TUM-VI matched-content fisheye breakdown](media/perfgs_ablation_and_fisheye_matched.png)

---

## 5. Native Fisheye (`KB4`/`RT8`) vs. Rectified Pinhole — Root-Cause & Matched-Content Study

### 5.1 Upstream Brush `RT8` Bug Fixes
Auditing Brush `1388f74c` on K1's `1280×1088` `rational_polynomial` (`RT8`, `113.2°` HFOV) lens uncovered **two real upstream shader bugs**, both fixed and verified in `recipes/brush-src/patches/`:
1. **`brush-1388f74c-rt8-corner-cull.patch`:** Upstream rejected valid extreme rays at `80.3°` (`2/25` corners culled). Fixed → **`25/25` corners visible**, **`0.0087 px` max centroid error**.
2. **`brush-1388f74c-rt8-gradient.patch`:** Upstream `RT8` backward Jacobian had a **`29.28%`** corner gradient error. Fixed → **`0.176%` max relative error** (finite-difference verified on Vulkan).
- Also enforced explicit OpenCV `[k1, k2, p1, p2, k3, k4, k5, k6]` → Brush `{k1, k2, k3, k4, k5, k6, p1, p2}` reordering (`camera_opencv_order` unit test).

### 5.2 Why Full-Frame Rectified Beat Full-Frame Native `KB4` on TUM-VI — Solved
On `tumvi_room1` (`120` frames: `105` train / `15` strict holdout, `512×512`, `LAS2-S` depth, idle GTX 1080 Ti `balanced 50k`), full-frame rectified (`23.02 dB` photo / `22.42 dB` plain) initially beat full-frame native `KB4` (`22.30 dB` photo / `21.61 dB` plain) even after Stipple's online vignette + affine exposure added `+0.68 dB`. Using our pure-Rust matched-content evaluator (`k1_splat_fisheye_eval`, `fisheye_eval.rs`, verified `3.33e-16` pose residual and `61.62 dB` calibrated grayscale reprojection):

| Evaluation Domain (`tumvi_room1`, 15 Strict Holdouts, GTX 1080 Ti) | Pixel Share | Stereo Depth Valid | Rectified Pinhole (`109.8°`, `1.0× sr`) | Native `KB4` Plain (`153.8°`, `2.04× sr`) | Native `KB4` + Photometric (`153.8°`, `2.04× sr`) |
|---|---:|---:|---:|---:|---:|
| Full-frame native eval *(unmatched FOV)* | 100% | 100% rect / 44.7% KB4 | `23.02 dB` (photo) / `22.42 dB` (plain) | `21.61 dB` | `22.30 dB` (`+0.68 dB`) |
| **Native KB4 Inner Region (`<= 109.8°`)** | **44.68%** (`117,137 px`) | **99.43%** | `23.02 dB` | `22.71 dB` | **`23.35 dB`** (**beats rect by `+0.33 dB`!**) |
| Native KB4 Outer Ring (`109.8°–153.8°`) | 33.80% (`88,600 px`) | **0.49%** | *outside FOV* | `22.87 dB` | `21.71 dB` |
| Native KB4 Dark Sensor Corners (`> 153.8°`) | 21.52% (`56,407 px`) | 0% | *outside FOV* | **35.44% of total MSE** | **44.71% of total MSE** |
| **Matched-Content Rectified Holdouts (`512×512`, `fx=180`, raw PLY)** | **100% identical px** | **100%** | `21.72 dB` / `0.8216 SSIM` (photo PLY) | `21.41 dB` / `0.8319` | **`22.45 dB` / `0.8334 SSIM`** (**KB4 WINS `+0.72 dB`!**) |

**Root Cause:** The full-frame gap was an **unmatched-FOV artifact** — the `21.52%` extreme dark corners beyond `153.8°` contributed **`44.71%` of total squared error**, and the `109.8°–153.8°` outer ring received `0.49%` stereo depth seeding. Inside the overlapping `109.8°` field of view, photometric native `KB4` scores **`23.35 dB`**, **beating rectified (`23.02 dB`)**, and when both exported PLYs are rendered into the exact same rectified holdout cameras (vignette cleanly factored out of the splats into the camera model), **native `KB4` beats rectified by `+0.72 dB` (`22.45 vs 21.72 dB`) while reconstructing `2.039×` more scene solid angle**.

### 5.3 K1 `1280×1088` `RT8` vs. X5 Hardware-Rectified `544×448`
Both `daytime_k1.clip` and `k1_stand_75s.k1clip` store **only X5 hardware GDC-rectified `544×448` frames** (no raw `1280×1088` K1 capture exists on disk). To validate end-to-end K1 `1280×1088` `RT8` training on GPU, we synthesized an inverse-GDC distorted `1280×1088` `RT8` dataset (`k1_daytime_rt8_invgdc`, explicitly labeled `inverse_gdc_from_rectified`, `78.88%` valid pixels) and trained `k1-mobile 25k` on idle GTX 1080 Ti:
- **End-to-end GPU training succeeded** with our `RT8` patches: `9.49 ms/step` (**`2.04×` slower** than `544×448` rectified's `4.65 ms/step`), `2,894 MiB` peak training VRAM, `33.45 dB` native valid-region PSNR (`27.95 dB` matched vs `33.56 dB` rectified because synthetic inverse-GDC black padding had no loss mask).
- **Engineering Verdict for Booster K1:** X5 hardware GDC rectification (`544×448`, `104.6°` HFOV) already retains **92.4% of raw HFOV and 98.1% of raw VFOV** (`1.256×` solid angle vs TUM-VI's `2.039×`) at **zero QCS8550 compute cost** with **`5.7×` fewer pixels** and **`2.04×` faster training steps** — making rectified `544×448` the clear on-robot default on Booster K1, while native `KB4`/`RT8` + photometric calibration is ready for >130° fisheye rigs.

---

## 6. Canonical Viewer (`rerun-canonical`) Pure-Rust SOG v2 Live Maps

All live and final recordings are encoded in **pure Rust** (`packages/k1-splat/crates/k1-splat-core/src/sog.rs`, `rerun_log.rs`, `k1_splat_sog_export`) using Morton-ordered lossless VP8L WebP planes (`SogSplats3D` + `GaussianSplats3D` stock-viewer preview) and optimized via `rerun-canonical rrd optimize`:

| Recording (`k1_daytime`, 50k SH1 Splats) | Raw `GaussianSplats3D` `.rrd` | Pure-Rust `SogSplats3D` `.rrd` | Compression | `rerun-canonical` Proof |
|---|---:|---:|---:|---|
| **Final 50k Map (splats only)** (`media/k1_daytime_splats_only_sog.rrd`) | `3,279,264 B` (`3.13 MiB`) | **`778,537 B` (`760 KiB`)** | **4.21×** | `SOG decode: 50 000 splats, SH degree 1, WebP 4.2 ms, GPU dequant 2.6 ms`, compute subgroups, **0 fallback** |
| **Final 50k Map + 30 RGBD Frames** (`media/k1_daytime_live_map_sog.rrd`) | `25,967,952 B` (`24.8 MiB`) | **`23,467,154 B` (`22.4 MiB`)** | `1.11×` total (`4.21×` splats) | `SOG decode: 50 000 splats, WebP 3.5 ms, GPU dequant 1.8 ms`, subgroups, **0 fallback** |
| **Live Growing Timeline Map (all 33 live batch snapshots + RGBD)** (`media/k1_daytime_live_growing_sog.rrd`) | `107,843,235 B` (`102.8 MiB`) | **`49,387,725 B` (`47.1 MiB`)** | **2.18× total** (**~3.4× splats**) | Plays back `24k → 36k → 48k → 50k` SOG snapshots live on `frame` timeline (`3.7–6.1 ms`/snapshot, compute subgroups, **0 fallback**) |

![Canonical viewer playback of growing temporal SogSplats3D live map](media/rerun_canonical_k1_live_growing_sog.png)

---

## 7. Booster K1 Real-Temperature Thermal Budget & `7.58 MB` Probe Binary for Tomorrow

### 7.1 K1 Hardware Status & Real-K1 GPU-Only Thermal Governor
- **No K1 probe tonight:** Booster K1 hung at 22:48 under a stereo run and cannot be power-cycled until morning. Our minimal probe binary is staged on `dgx-spark` ready for tomorrow.
- **Real K1 thermal telemetry fix:** After warm-up on Booster K1, the **CPU idles at `92–95 °C`** while the **Adreno 740 GPU idles at `~82 °C`** under `slam-rs` (with hardware GPU thermal abort at **`92 °C`**). Our updated Rust (`thermal.rs`) and Python (`thermal.py`) `ThermalGovernor` therefore:
  1. Reads **GPU thermal zones ONLY** (`gpuss*`/`gpu*`, explicitly excluding `cpu*`/`cpuss*` so a `94 °C` CPU never causes false deferral).
  2. Regulates BOTH GPU temperature and our own **rolling 1-second added GPU duty cycle (`added_gpu_duty`)**:
     - **`<= 86 °C` (Normal, including `~82 °C` idle baseline):** up to **`15%`** added GPU duty.
     - **`86–88 °C` (Throttled):** linear duty ramp **`15% → 5%`**.
     - **`>= 89 °C` (Hard Deferred, `3 °C` safety margin below `92 °C` abort):** **`0%`** duty, hot-latched until GPU cools to **`<= 85 °C`**.
  3. Never pins CPU cores `{4, 5}` and touches zero robot control / ROS topics.

### 7.2 Adreno 740 Latency & Duty-Cycle Throughput Budget (Calibrated from Idle Proxies)
Calibrating Adreno 740 (`3.4 TFLOPS`, `67 GB/s`) from idle bandwidth-bound Vulkan proxies (GTX 1080 Ti `7.22×` BW, RTX 3060 `5.37×` BW, Apple M4 `1.79×` BW) for our winning **`SH0 + Morton + STBN 25%` (no pyramid)** config at `544×448`:

| K1 Gaussian Budget (`544×448`, `SH0+Morton+STBN25`) | Est. Adreno 740 `ms/step` *(opt / central / cons)* | `@ 82–86 °C` (`15%` duty) | `@ 87 °C` (`10%` duty) | `@ 88 °C` (`5%` duty) | `@ >=89 °C` |
|---:|---:|---:|---:|---:|---:|
| **10,000** | `22.0 / 34.5 / 50.0 ms` | **4.35 steps/s** | `2.90 steps/s` | `1.45 steps/s` | `0` (deferred) |
| **15,000** *(recommended K1 default)* | `25.0 / 39.0 / 58.0 ms` | **3.85 steps/s** | `2.56 steps/s` | `1.28 steps/s` | `0` (deferred) |
| **25,000** *(high-detail K1 cap)* | `29.6 / 46.4 / 68.5 ms` | **3.23 steps/s** | `2.16 steps/s` | `1.08 steps/s` | `0` (deferred) |

At `3.2–4.4 steps/s` continuous background training alongside `slam-rs` + `60 fps` HTP `LAS2-S` depth, a 15-second room traversal accumulates `~50–65` burst steps plus dense stereo depth seeding (reaching `~29–31 dB` online, refining toward `33+ dB` during stationary pauses without exceeding `86–88 °C`).

### 7.3 Minimal `<= 9 MiB` K1 Probe Binary Staged for Tomorrow
The full CLI (`103 MB`) exceeded K1's `<= 9 MiB` single-transfer limit. We built a dedicated zero-bloat standalone Rust probe (`packages/k1-splat/crates/k1-splat-probe/`: zero Rerun/LPIPS/image/tokio/clap/serde_json, `opt-level = "z"`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, fixed-address stripped ELF) achieving **`7.23 MiB` uncompressed (13.6× smaller)**:
- **Host:** `dgx-spark` (aarch64 Linux — native K1 ABI)
- **Uncompressed binary:** `/home/pablo/work/k1-splat-release/k1-splat-probe-aarch64-vulkan` (**`7,584,424 bytes` = `7.23 MiB`**, well under `9 MiB`!)
- **Compressed transfer options:** `.xz` = `2,838,504 B` (`2.71 MiB`), `.zst` = `3,285,127 B` (`3.13 MiB`)
- **Audit:** `sha256: f2cf347b1ace5e4d68cdd34da1997920171a20cca736f898242b3cab713f36fe` · **0 CUDA dynamic libs** (`libc`, `libm`, `libgcc_s` only) · **max `GLIBC_2.35`** · self-contained synthetic `544×448` K1 geometry (zero dataset transfer needed) · GPU-only `>= 89 °C` hard abort checked before every step!
- **Safe 1-command probe for tomorrow:**
  ```bash
  ./k1-splat-probe-aarch64-vulkan --gaussians 10000,15000,25000 --warmup 2 --steps 5 --max-gpu-temp-c 89.0
  ```

---

## 8. Verification & Artifacts
- **Rust unit & GPU tests:** `40/40` unit tests PASS on aarch64 `dgx-spark` (`0.85 s`, 0 warnings) + `2/2` `k1-splat-probe` tests PASS + `6/6` Vulkan GPU fisheye/RT8/photometric tests PASS + `37/37` tests PASS on Brush `94ee1d8f` on GTX 1080 Ti.
- **Monorepo Gates:** `pixi run -e k1-splat-dev --frozen gate` (**PASS**: ruff 0, pyrefly 0, vulture 0, pytest-beartype 11/11) and `pixi run -e ci --frozen ci` (**PASS**: repo ruff 0, `ci/tests` 495/495, `pixi lock --check` ✔).
- **Artifacts for Visual Page & Inspection:**
  - Data: `results/runs.json` (`42` schema-validated records), `results/live_streaming.json`, `results/perfgs_ablation.json`, `results/fisheye_matched_eval.json`, `results/k1_thermal_budget.json`, `results/bench_scaling.json`, `results/status.json`.
  - Canonical Viewer `.rrd`s: `media/k1_daytime_live_growing_sog.rrd` (`47.1 MiB`, 33 temporal SOG snapshots), `media/k1_daytime_splats_only_sog.rrd` (`760 KiB`), `media/k1_daytime_live_map_sog.rrd` (`22.4 MiB`).
  - Figures & Screenshots: `media/live_streaming_curves_4hosts.png`, `media/perfgs_ablation_and_fisheye_matched.png`, `media/rerun_canonical_k1_live_growing_sog.png`, `media/rerun_canonical_k1_sog.png`, `media/rerun_canonical_k1_sog_closeup.png`, `media/fisheye_vs_rectified_hero.png`, `media/cross_host_scaling_and_k1_budget.png`, plus raw logs in `logs/`.
