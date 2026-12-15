# `k1-splat`: Pure-Rust Real-Time Stereo Gaussian Splatting SLAM on Brush (`wgpu`)

Adds `packages/k1-splat` (pure-Rust runtime over Brush/CubeCL `wgpu` — zero Python, PyTorch, or CUDA in the runtime path) and three additive `recipes/brush-src` patches to build a live Gaussian splat map from `slam-rs` VIO poses and K1 `LAS2-S` metric stereo depth, targeting Booster K1 (aarch64 Adreno 740 Vulkan), desktop Vulkan, and Apple Silicon Metal.

## Branch Stack (Local Only)
- **PR branch:** `k1/stereo-splat-pr` (`9f3f069f1`, 4 commits off `origin/main` `b6e116c7a`):
  1. `407e1620f` `brush-src`: fix `RT8` fisheye corner culling & corner gradient (`25/25` corners, `0.0087 px`, `0.176%` grad err) and add STBN empty-tile (`count == 0`) backward compaction.
  2. `d9e79f2af` `packages/k1-splat` Rust crates: `k1-splat-core` (camera-paced `live` trainer, per-stage latency profiler, PERF-GS `SH0`/Morton/STBN, native `KB4`/`RT8` + online vignette/exposure, `apply_pose_revisions` rigid loop-closure re-anchoring, pure-Rust `SogSplats3D` v2 encoder, real-K1 GPU-only `ThermalGovernor`), `k1-splat-cli`, and standalone `k1-splat-probe` (`7.23 MiB` stripped aarch64 Vulkan binary for K1's `<= 9 MiB` transfer limit).
  3. `e610fb94a` `packages/k1-splat` offline Python tooling (`k1_splat`: config, X5 calibration, thermal/budget mirror, `compact_rrd.py` for `rr.VideoStream(AV1)` + `DepthVideoStream`) and `pytest-beartype` suite.
  4. `9f3f069f1` workspace registration (`pixi.toml`, `pyrefly.toml`, `.gitignore`, `pixi.lock`).
- **Optional stacked branch (needs Pablo's OK):** `k1/stereo-splat-pr-brush94` (`15ea346df`, +1 commit) stages the 4 rebased patches for upstream Brush `94ee1d8f` (`#512 SnugBox/AccuTile`, `#565 native CubeCL Metal`).

## Numbers (Strict Held-Out Frames Only; Zero Post-Sequence Training in Live Mode)

### Live Camera-Rate Mode (`k1-splat live`, `k1_daytime` 15 Hz, 20 holdouts, idle GPUs)
Final PERF-GS winner (`SH0 + Morton/4 + STBN 25%`, no pyramid, `25k` budget, low-latency admission) measured on staged Brush `94ee1d8f` (baseline Brush `1388f74c` live runs in parentheses):

| Machine (Idle GPU) | Mode / Backend | Sustained Steps/s | Mean ms/step | Keyframe Latency Med / p95 (ms) | Holdout PSNR | SSIM | LPIPS ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| **RTX 5090** (`pablo-dl-server`, lock) | Live 15 Hz, Vulkan | **564.9** *(258.5)* | **1.63** *(2.60)* | **4.8 / 39.1** *(243 / 354)* | **34.19 dB** | 0.9522 | 0.2947 |
| **GTX 1080 Ti** (`pablo-alienware`) | Live 15 Hz, Vulkan | **229.1** *(92.8)* | **3.83** *(6.40)* | **12.4 / 41.8** *(429 / 2378)* | **34.11 dB** | 0.9501 | 0.3029 |
| **RTX 3060** (`pablo-ubuntu`) | Live 15 Hz, Vulkan | **133.0** *(65.9)* | **6.79** *(8.33)* | **19.4 / 96.0** *(666 / 1068)* | **33.63 dB** | 0.9462 | 0.3165 |
| **Apple M4** (`mac-mini`) | Live 15 Hz, Metal (`#565`) | **100.5** *(43.7)* | **9.24** *(17.69)* | **30.4 / 52.5** *(875 / 1343)* | **33.76 dB** | 0.9471 | 0.3154 |
| **Booster K1 Adreno 740** *(ESTIMATED — NOT YET RUN)* | Keyframe-only aarch64 Vulkan | **1.1–4.3** *(5–15% duty, est.)* | **34.5–46.4** *(est.)* | ~2.5–5.0 s *(batch, est.)* | ~32.5–33.5 dB *(est.)* | — | — |

- **Same-clip M4 concurrency (`daytime_k1`, `slam-rs` Metal + `k1-splat live` Metal):** 30 Hz paced holds **30.0 FPS SLAM** (`0%` loss, `450/450` tracked) + **81.7 steps/s splat** (`35.5 ms` med lat, `33.72 dB`); saturated unthrottled holds **555.4 FPS SLAM** (`-29.1%`, 0 resets) + **156.0 steps/s splat** (`16.2 ms` med lat, `34.03 dB`).
- **Online loop-closure rigid Gaussian re-anchoring (`apply_pose_revisions`, idle GTX 1080 Ti, `50k` splats, `2.39–2.65 ms`):** immediate zero-step holdout gain **`+0.82 dB`** on `k1_daytime` (final `33.19` vs `21.98 dB` no-LC) and **`+0.81 dB`** on closed-loop `tumvi_room1` (final `22.65` vs `20.18 dB` no-LC); GPU render invariance max diff `2.38e-7`.

### Offline-Incremental Reference (`k1-splat train`, 750 steps) & Ablations (Measured)
- **PERF-GS ablation (`25k`, 600 steps, idle GPUs):** `SH0 + Morton + STBN 25%` (no pyramid) cuts `ms/step` by **`-31.4%`** and `t@33 dB` by **`-25.0%`** (`2.34 s`) on GTX 1080 Ti; **`-23.2%`** / **`-21.6%`** (`3.96 s`) on RTX 3060.
- **Real K1 HTP W8A8 depth (`balanced 50k`, DGX Spark GB10 *shared GPU ~94%*):** `33.94 dB / 0.9483 SSIM / 0.3136 LPIPS` (`15.77 ms/step` under contention).
- **Matched-content fisheye (`tumvi_room1`, idle GTX 1080 Ti):** native `KB4` + photometric beats rectified inside the shared `109.8°` cone (`23.35 vs 23.02 dB`) and on matched raw PLY renders (`22.45 vs 21.72 dB`, `+0.72 dB`) with `2.039×` solid angle. On K1, X5 hardware-rectified `544×448` retains `92.4%` HFOV at `2.04×` faster steps than `1280×1088` `RT8`.

### Booster K1 Status (Not Yet Run on Hardware)
- **Not yet run on K1:** K1 hung at 22:48 under a separate stereo run and could not be power-cycled overnight; K1 was 100% untouched.
- **Ready for tomorrow:** stripped aarch64 Vulkan probe staged on `dgx-spark` at `/home/pablo/work/k1-splat-release/k1-splat-probe-aarch64-vulkan` (**`7,584,424 B` = `7.23 MiB` uncompressed**, `2.71 MiB` `.xz`, `sha256: f2cf347b1ace5e4d68cdd34da1997920171a20cca736f898242b3cab713f36fe`, 0 CUDA libs, max `GLIBC_2.35`, GPU-only `>= 89 °C` hard abort ignoring `92–95 °C` CPU idle).

### Canonical Viewer (`rerun-canonical`) Rerun Evidence
- Live growing map compressed **`18.2×`** vs raw (`107.84 MB` raw → `49.39 MB` SOG+raw RGBD → `26.52 MB` 50k SH1 SOG+AV1+DepthVideo → **`5.92 MB`** 25k SH0 headline SOG+AV1+DepthVideo): `rr.VideoStream(AV1)` + 10-bit lossless AV1 `DepthVideoStream` + temporal `SogSplats3D`.
- Pixel-verified in `rerun-canonical` (subgroups compute kernels, `3.5–5.3 ms` SOG decode, 0 fallback, 0 blank frames; see `media/rerun_canonical_k1_headline_sh0_25k_sog_av1.png` and `media/rerun_canonical_k1_compact_sog_av1.png` on `k1/stereo-splat-slam`). Note: raw `GaussianSplats3D` can flash one blank frame during live timeline scrubbing in `rerun-canonical`; logging `SogSplats3D` avoids this completely.

## Optional Follow-Up: What the Coordinated Brush `94ee1d8f` Bump Touches
Kept off `k1/stereo-splat-pr` (staged on `k1/stereo-splat-pr-brush94`) because bumping Brush `1388f74c → 94ee1d8f` (`-7.5%` Vulkan step, **`2.81×` Apple M4 Metal** step) requires a coordinated Burn `0.22.0-pre.3 → 0.23.0-pre.2` + CubeCL `brush/fixes-68fff47` bump across both consumers:
1. `recipes/brush-src/recipe.yaml` — bump `rev` to `94ee1d8f` and swap the 4 patch filenames to `packages/k1-splat/patches-94ee1d8f/brush-94ee1d8f-*.patch`.
2. `recipes/brush-src/patches/` — replace the 4 `brush-1388f74c-*.patch` files with the 4 rebased `brush-94ee1d8f-*.patch` files.
3. `packages/gsplat-rust-renderer/Cargo.toml` (+ `Cargo.lock`) — bump `burn` to `=0.23.0-pre.2` (pinned rev `bb4d9ddd`, since Burn `main` moved to `0.23.0-pre.3`), add `[patch."https://github.com/tracel-ai/cubecl"]` (`branch = "brush/fixes-68fff47"`), and verify `gsplat-train` / `gsplat-cli` against `brush-render`/`brush-train` APIs.
4. `packages/k1-splat/Cargo.toml` (+ `Cargo.lock`) — same `burn = "=0.23.0-pre.2"` + CubeCL patch block (already verified `46/46` tests green on GTX 1080 Ti + live verified on 5090, 1080 Ti, 3060, and M4 Metal).
5. Root `pixi.lock` — re-lock `brush-src` on a `linux-64` host (`CONDA_OVERRIDE_CUDA=13.0 pixi lock`).

## Verification
- Rust tests (`k1-splat-core` + `k1-splat-cli` + `k1-splat-probe`): `45/45` + `1/1` + `2/2` PASS on aarch64 `dgx-spark` (0 warnings), `6/6` Vulkan GPU fisheye/RT8/photometric tests PASS, `46/46` PASS on Brush `94ee1d8f` on GTX 1080 Ti.
- Monorepo CI: `pixi run -e ci --frozen ci` PASS (repo ruff 0, `ci/tests` `495/495`, `pixi lock --check` ✔).

Gate: k1-splat-dev gate on pablo-dl-server @ 9f3f069f1
