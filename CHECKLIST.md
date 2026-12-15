# K1 Real-Time Stereo Gaussian Splatting SLAM — Final Checklist

Start: 2026-12-14 22:30 CST | Finished: 2026-12-15 00:30 CST (`2h05m / 6h30m`) | Branch: `k1/stereo-splat-slam`

> **SAFETY AUDIT:** Booster K1 was **100% OFF LIMITS** (zero SSH, zero copies, zero runs; K1-ready aarch64 Vulkan probe binary handed to Coordinator `0170a913`). Zero robot control or ROS code. Local commits only (zero pushes, zero PRs, zero upstream issues). Disk floors respected on every machine (`pablo-dl-server: 89 GB >= 60 GB`, `dgx-spark: ~480 GB >= 80 GB`, `pablo-ubuntu: 27 GB >= 15 GB`, `mac-mini: 19 GB >= 5 GB`).

## Step 0 — Paper Identification & Monorepo Survey
- [x] Identified "Stipple V2" → **Stipple: Real-Time Photometric 3DGS with Visual-Inertial SLAM** (`arXiv:2608.00931v2`, Northoff, de Mayo, Cremers, TUM/MCML, v2 Dec 2026)
- [x] Identified "PerfGS" → **PERF-GS** (`github.com/electronicarts/perf-gs`, EA SEED, Dec 2026) + FastGS/Faster-GS/DashGaussian/SprintGS
- [x] Surveyed `recipes/brush-src`, `packages/gsplat-rust-renderer`, `packages/slam-rs`, `packages/insta360-io`, and read-only `k1-stereo-depth`
- [x] Wrote Step 0 findings in `REPORT.md` and notified Coordinator `0170a913` within 20 min

## Phase 1 — Real Datasets & `dgx-spark` Build Infrastructure
- [x] Prepared K1 `daytime_k1` dataset (`159` frames: `139` train / `20` strict holdout, `544×448` rectified, `slam-rs` VIO poses, `LAS2-S` depth + real K1 HTP W8A8 dumps)
- [x] Prepared real native fisheye dataset (`tumvi_room1_fisheye` `153.8°` KB4 vs `tumvi_room1_rectified` `109.8°` pinhole, `120` frames: `105` train / `15` strict holdout, `LAS2-S` rectified depth)
- [x] Staged compiling `packages/k1-splat` Rust+Brush workspace on `dgx-spark` (`rustc 1.98.1`, shared `CARGO_TARGET_DIR`)

## Phase 2 — Parallel Implementation & Line-by-Line Lead Audit (W1–W5)
- [x] **W1 (`bc225f299`):** Stipple v2 incremental Brush trainer (`seeding.rs`, `incremental.rs`, `metrics.rs`, `rerun_log.rs`, `main.rs`) — audited line-by-line
- [x] **W2 (`7d7c49dbf`):** Verified KB4 & K1 RT8 projection/gradients + discovered & fixed 2 upstream Brush RT8 bugs (`25/25` corners, `0.176%` grad err) + Stipple v2 online vignette & exposure (`photometric.rs`) — audited line-by-line
- [x] **W3 (`84cd232d9`):** PERF-GS STBN 25% sparse pixel supervision + compacted Brush backward rasterizer (`brush-1388f74c-stbn-skip.patch`), Morton Z-order, DashGaussian pyramid — audited line-by-line; Lead added `count == 0` empty-tile early-exit guard and eliminated redundant `image_loss_eval` pass (`dc1f43f23`, -24% M4 Metal latency)
- [x] **W4 (`8cc8899aa`):** Rust `thermal.rs` K1 Adreno 740 governor + `AGENTS.md`-compliant Python `packages/k1-splat/k1_splat/` — audited line-by-line
- [x] **W5 (`af6682f7a`):** Unified trainer presets, photometric eval (vignette-only on holdout), thermal scheduling, and `bench-step` CLI — audited line-by-line (`33/33` Rust tests PASS, 0 warnings)

## Phase 3 — Independent Lead Reruns & 4-Host Portability Matrix
- [x] **RTX 5090** (`pablo-dl-server`, idle Vulkan under `/tmp/gpu-5090.lock`): `k1_daytime` `33.89 dB` in `8.09 s` (`17.17 map FPS`), `k1-mobile 25k` `33.22 dB` in `6.75 s` (`20.60 map FPS`, `5.49 ms/step`), `bench-step` `10k–100k` (`2.01×` faster @ 50k)
- [x] **RTX 3060** (`pablo-ubuntu`, 0% idle weak-GPU Vulkan proxy, zero build): `k1_daytime` `33.89 dB` in `14.20 s`, `k1-mobile 25k` `33.25 dB` in `11.28 s` (`8.69 ms/step`), `bench-step` `10k–100k` (`2.02×` faster @ 100k)
- [x] **DGX Spark GB10** (aarch64 Vulkan, shared ~94%): `k1_daytime` `33.88 dB` (`33.94 dB` with K1 HTP W8A8 depth!), `k1-mobile 25k` `33.56 dB` in `12.26 s` (`11.10 ms/step`), `tumvi_room1` native KB4 (`22.28 dB`, `2.039×` coverage) vs rectified (`23.04 dB`)
- [x] **Mac mini M4** (arm64 Metal, idle, zero CUDA): `k1_daytime` `k1-mobile 25k` `33.56 dB` in `15.02 s` (`16.52 ms/step`, `9.25 map FPS`), `tumvi_room1` KB4 `21.47 dB` in `16.93 s`
- [x] **K1 Adreno 740 Budget & Probe Binary:** Derived proxy-calibrated Adreno 740 thermal budget (`35.8–46.4 ms/step` central at `10k–25k` -> `2.2–5.6 steps/s` at `10–20%` duty); staged verified stripped `k1-splat-aarch64-vulkan-k1probe` (`103 MB`, `GLIBC <= 2.35`, zero CUDA, `Build ID`) + `k1_daytime_probe8` (`3.1 MB`) on `dgx-spark` and notified Coordinator `0170a913`

## Phase 4 — Monorepo Gates, Rerun Media & Final Deliverables
- [x] Registered `packages/k1-splat` in `pixi.toml`, `pyrefly.toml`, `.gitignore`, `recipes/brush-src/recipe.yaml`, and `pixi.lock`
- [x] Passed `pixi run -e k1-splat-dev --frozen gate` (10/10 pytest-beartype, ruff, pyrefly, vulture) AND `pixi run -e ci --frozen ci` (495/495 ci/tests, ruff, `pixi lock --check`)
- [x] Generated `rerun rrd optimize`d live map recordings (`media/k1_daytime_live_map.rrd`, `media/tumvi_fisheye_live_map.rrd`), pixel-verified held-out hero figures (`media/fisheye_vs_rectified_hero.png`, `media/cross_host_scaling_and_k1_budget.png`), archived raw logs (`logs/`), and validated `results/runs.json` (24 runs) via `k1_splat.config.load_runs`
- [x] Cleaned temporary scratch across hosts and committed final deliverables on local branch `k1/stereo-splat-slam`
