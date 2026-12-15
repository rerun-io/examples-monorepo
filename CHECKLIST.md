# K1 Real-Time Stereo Gaussian Splatting SLAM — Checklist

Start: 2026-12-14 22:30 CST | Budget: 6h30m (until 05:00 CST) | Branch: `k1/stereo-splat-slam`

> **SAFETY RULES:** K1 robot is strictly OFF LIMITS (no SSH, no copies, no runs; hand K1-ready aarch64 Vulkan binary to Coordinator `0170a913`). No robot control/ROS code. Local commits only (no push, no PR, no upstream issues). Disk floors: `dgx-spark >= 80 GB`, `pablo-dl-server >= 60 GB`, `pablo-ubuntu >= 15 GB`, `mac-mini >= 5 GB`.

## Step 0 — Paper Identification & Monorepo Survey (0h00–0h30)
- [x] Identify "Stipple V2" → **Stipple: Real-Time Photometric 3DGS with Visual-Inertial SLAM** (`arXiv:2608.00931v2`, Northoff et al., TUM/MCML, Dec 2026)
- [x] Identify "PerfGS" → **PERF-GS** (`github.com/electronicarts/perf-gs`, EA SEED, Dec 2026) + complementary FastGS/Faster-GS/SprintGS/DashGaussian
- [x] Survey monorepo assets: `recipes/brush-src` (already has `KannalaBrandt4` + `RadialTangential8`), `packages/gsplat-rust-renderer`, `packages/slam-rs`, `packages/insta360-io`, `k1-stereo-depth` worktree
- [x] Write Step 0 findings to `REPORT.md`, `ARCHITECTURE.md`, `CHECKLIST.md`, `results/status.json` and notify Coordinator `0170a913`

## Phase 1 — Datasets & Build Infrastructure on `dgx-spark` (0h30–1h15)
- [ ] Prepare K1 `daytime_k1.clip` dataset bundle (`slam-rs` VIO poses + `LAS2-S` dense stereo depth + strict train/holdout split) on `dgx-spark`
- [ ] Prepare real native fisheye dataset bundle (`TUM-VI room1` KB4 fisheye + rectified pinhole twin + stereo depth + `slam-rs` poses + strict train/holdout split) + K1 RT8 native-vs-rectified evaluation geometry
- [ ] Set up `dgx-spark` worktrees & shared `CARGO_TARGET_DIR` (`/home/pablo/work/k1-splat-target`) with pinned `brush-src`

## Phase 2 — Parallel Implementation via Audited Astra Workers (1h15–4h00)
- [ ] **W1 (`k1/splat-incremental`):** Stipple v2 incremental Brush trainer (keyframe/anchor batching, render-error + depth-seeded Gaussians, voxel occupancy dedup, Gaussian budget `B` prune, inverse-depth + anisotropy losses, rigid pose-update handler, live Rerun `.rrd` logging, held-out PSNR/SSIM/LPIPS)
- [ ] **W2 (`k1/splat-fisheye`):** Verify/fix Brush `KB4` & `RT8` forward/backward Jacobians, depth-to-fisheye seeding, online radial vignette + affine exposure calibration, fisheye vs rectified comparison harness
- [ ] **W3 (`k1/splat-fast-train`):** PERF-GS STBN sparse pixel backward mask (25%/50%), Morton Z-order splat reordering, DashGaussian pyramid schedule, Faster-GS truncation & SH-0/1 fast mode, controlled ablation suite
- [ ] **W4 (`k1/splat-pkg-budget`):** `packages/k1-splat/` Python+Rust monorepo package (`AGENTS.md`, jaxtyping, pyserde, Rerun `.rrd`), K1 Adreno 740 thermal duty-cycle governor (`< 88°C` throttle / `90°C` pause), aarch64 Vulkan release binary

## Phase 3 — Lead Audit, Independent Reruns & Cross-Host Benchmarks (4h00–5h45)
- [ ] Audit every Astra worker diff line-by-line (check for skipped tests, training-frame leakage, hidden downscaling, timer exclusions, pose cheating)
- [ ] Independently run all K1 rectified, K1 RT8, and TUM-VI KB4 fisheye vs rectified benchmarks on `dgx-spark` (GB10 aarch64 Vulkan)
- [ ] Run proxy & reference benchmarks: `pablo-dl-server` (RTX 5090 under `/tmp/gpu-5090.lock`), `pablo-ubuntu` (RTX 3060 weak-GPU proxy), `mac-mini` (Apple M4 Metal via wgpu)
- [ ] Measure per-step & per-Gaussian scaling curves (`10k`, `25k`, `50k`, `100k`) and derive K1 Adreno 740 thermal/duty-cycle budget estimate
- [ ] Package K1-ready aarch64 Vulkan probe binary (verify glibc compatibility, zero CUDA deps) and notify Coordinator `0170a913`

## Phase 4 — Final Integration, Gate, Rerun Media & Report (5h45–6h30)
- [ ] Run `pixi run -e k1-splat-dev --frozen gate` + `pixi run -e ci --frozen ci`
- [ ] Generate compacted Rerun `.rrd` (`rerun rrd optimize`) of live incremental map + poses + depth and before/after renders in `media/`
- [ ] Finalize `REPORT.md`, `ARCHITECTURE.md`, `CHECKLIST.md`, `results/status.json`, `results/runs.json` and commit on `k1/stereo-splat-slam`
