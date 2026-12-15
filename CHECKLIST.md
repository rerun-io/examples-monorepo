# K1 Real-Time Stereo Gaussian Splatting SLAM — Final Checklist

Branch: `k1/stereo-splat-slam` (local commits only; no push, no PR, no upstream issues)

> **SAFETY & RUNTIME AUDIT:**
> - **Pure-Rust runtime:** trainer, fisheye projection, PERF-GS speed-ups, async camera-rate ingest, thermal governor, and SOG v2 Rerun logging are all pure Rust (`wgpu`/Brush/CubeCL, Rerun Rust SDK). Zero Python, PyTorch, or CUDA in the runtime path.
> - **Booster K1 100% OFF LIMITS:** zero SSH, zero copies, zero runs (K1 hung at 22:48 under a separate stereo run; `7.23 MiB` probe binary staged for tomorrow). Zero robot control or ROS code.
> - **Idle GPUs for timings:** all live-mode timings and PERF-GS time-to-PSNR ablations measured on idle RTX 5090 (under `/tmp/gpu-5090.lock`), idle GTX 1080 Ti (`pablo-alienware`), idle RTX 3060 (`pablo-ubuntu`), and idle Apple M4 (`mac-mini`). All DGX Spark GB10 rows explicitly tagged `dgx-spark-gb10-shared-gpu`.

## Step 0 — Papers & Monorepo Reuse
- [x] Resolved **"Stipple"** (`arXiv:2608.00931v2`, Northoff, de Mayo, Cremers, TUM/MCML; supports `LAS2`) — full paper digest, stack mapping, and deviations in `REPORT.md` §2.1
- [x] Resolved **"PerfGS"** (`github.com/electronicarts/perf-gs`, EA SEED) — complete ported vs. unported technique inventory in `REPORT.md` §2.2
- [x] Reused monorepo `recipes/brush-src`, `packages/gsplat-rust-renderer` (`SogSplats3D` contract & `gsplat_core::sog` parity), and `packages/canonical-viewer` (`rerun-canonical`)
- [x] Evaluated upstream Brush **`1388f74c` → `94ee1d8f`** (`#512 SnugBox/AccuTile`, `#565 native CubeCL Metal`): `-7.5%` step / `-27.4%` total wall on idle GTX 1080 Ti (`balanced 50k`), staged 4 rebased patches in `packages/k1-splat/patches-94ee1d8f/` while keeping `recipes/brush-src` lock-compatible with `packages/gsplat-rust-renderer`

## Phase 1–2 — Core Package, Fisheye Fixes & Fast Training (W1–W5, Audited)
- [x] Prepared K1 `daytime_k1` (`139` train / `20` holdout, `slam-rs` poses, `LAS2-S` FP32 + real K1 HTP W8A8 depth) and `tumvi_room1` (`105` train / `15` holdout, native `KB4` `153.8°` vs rectified `109.8°`)
- [x] Fixed 2 upstream Brush `RT8` shader bugs (`brush-1388f74c-rt8-corner-cull.patch` → `25/25` corners, `0.0087 px`; `brush-1388f74c-rt8-gradient.patch` → `0.176%` grad err) + Stipple online vignette & exposure (`photometric.rs`)
- [x] Ported PERF-GS STBN 25% sparse pixel supervision + compacted backward rasterizer (`brush-1388f74c-stbn-skip.patch` with `count == 0` tile guard), Morton Z-order, SH0/SH1, pruning, and removed redundant SSIM eval pass (`dc1f43f23`)

## Phase 3–5 — Live Mode, PERF-GS Ablation, Matched Fisheye, Canonical SOG & Real-K1 Probe (W6–W9 + Lead)
- [x] **True Live Camera-Rate Mode (`live.rs`, `k1-splat live`):** async capture thread + waiting pool + background Brush training + zero post-sequence training; measured per-keyframe insert-to-visible latency, sustained steps/s, and held-out PSNR over time across **RTX 5090, GTX 1080 Ti, RTX 3060, and Apple M4 Metal** (`results/live_streaming.json`, `media/live_streaming_curves_4hosts.png`)
- [x] **Controlled 12-Row PERF-GS Ablation (Time-to-Target Held-Out PSNR):** measured on idle **GTX 1080 Ti** and idle **RTX 3060** (`results/perfgs_ablation.json`, `media/perfgs_ablation_and_fisheye_matched.png`); discovered `0.5×` pyramid hurts `544×448` K1 SLAM and validated `sh0 + morton + stbn25` (no pyramid) cutting `ms/step` by `-31.4%` and `t@33 dB` by `-25.0%` (`1080 Ti`) / `-23.2%` and `-21.6%` (`3060`)
- [x] **Matched-Content Fisheye Investigation (`fisheye_eval.rs`) + K1 `1280×1088` RT8:** proved `>153.8°` corners caused `44.71%` of full-frame KB4 MSE, inner `109.8°` KB4 (`23.35 dB`) beats rectified (`23.02 dB`), and matched-content raw KB4 PLY beats rectified PLY by `+0.72 dB` (`22.45 vs 21.72 dB`) with `2.039×` coverage; verified end-to-end K1 `1280×1088` inverse-GDC RT8 GPU training (`9.49 ms/step`, `2.04×` slower than `544×448`)
- [x] **Canonical Viewer (`rerun-canonical`) Pure-Rust SOG v2 Live Maps (`sog.rs`, `rerun_log.rs`):** logged temporal growing `SogSplats3D` snapshots on the live timeline (`107.84 → 49.39 MB`, `2.18×` total / `~3.4×` splats; final 50k map `3.28 → 0.78 MB`, `4.21×`); verified subgroup compute decode (`3.7–6.1 ms`, zero fallback) and screenshots in `rerun-canonical`
- [x] **Real-K1 GPU-Only Thermal Governor (`thermal.rs`, `thermal.py`):** fixed to read GPU zones ONLY (`gpuss*`/`gpu*`, ignoring `92–95 °C` CPU idle), `82 °C` GPU baseline, `86–88 °C` linear ramp (`15% → 5%` duty), `>=89 °C` hard defer, `<=85 °C` resume + rolling 1s self-load cap
- [x] **Minimal `<= 9 MiB` K1 Probe Binary (`k1-splat-probe`):** **`7,584,424 B` (`7.23 MiB` uncompressed, `2.71 MiB` `.xz`)**, zero CUDA, max `GLIBC_2.35`, GPU-only `>= 89 °C` thermal stop, staged on `dgx-spark` for tomorrow's K1 run

## Final Gates, Cleanup & Hand-Off
- [x] Updated `ARCHITECTURE.md`, `REPORT.md`, `CHECKLIST.md`, `results/*.json` (timestamps from live system clock), and `media/` plots & `rerun-canonical` screenshots
- [x] Passed `40/40` Rust core unit tests, `2/2` probe tests, `k1-splat-dev gate`, and monorepo `ci`
- [x] Cleaned temporary scratch across `pablo-dl-server`, `pablo-ubuntu`, `pablo-alienware`, and `mac-mini`; verified all disk floors met
