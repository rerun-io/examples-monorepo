# K1 Stereo Depth 60 fps — Overnight Lead Checklist

> **CRITICAL SAFETY RULE (INFERENCE ONLY — ROBOT MUST NOT MOVE):**
> Never run, start, stop, restart, configure, or send commands to anything that can actuate the robot: motion, locomotion, joint, motor, controller, ROS or agent services and topics, the SDK's control APIs, or mode/damping changes. Never publish to any robot topic. The robot stays in damping mode. Never pin to CPU cores 4–5. Follow Coordinator's strict K1 survival rules (one life left): `rsync --bwlimit=1000`, `<= 5 MB` transfers when possible, >= 60 s cool-down before transfers, CPU start <= 90°C when achievable, hard abort at **97°C CPU / 92°C GPU**, no `LAS2-M` on K1, leave `~/k1diag` running, log every `sudo` command (**0 run on K1 main board**).

Start: 2026-12-14 20:55 CST | Budget: 8h (until ~05:00 CST) | Branch: `k1/stereo-depth-60fps`

## Phase 1 — Discovery, Hardware & Baseline
- [x] Probe K1 QCS8550 hardware: CPU/RAM/disk/thermals (`nspss` 76–80°C, `gpuss` ~83°C), Adreno 740 (Vulkan + OpenCL), Hexagon HTP v73 NPU
- [x] Verify QNN SDK v2.28 on K1: `qnn-platform-validator` PASS on BOTH DSP (HTP v73) and GPU (Adreno 740 OpenCL) without sudo
- [x] Verify X5 stereo camera stream (`192.168.127.10:7654`): live 60.00 fps 544×448 rectified NV12, `fx=fy=207.543`, `B=0.069824 m`, 1 TCP client at a time (hence `--tee-listen`)
- [x] Sync QNN SDK v2.28 x86_64 tools from K1 to `pablo-dl-server` and verify `qnn-onnx-converter` + `qnn-context-binary-generator`
- [x] Capture K1 live stereo frameset and extract 10 real K1 daytime stereo pairs from `daytime_k1.clip`
- [x] Decode full 490-byte X5 `CalibPayload` (raw 1280×1088 `rational_polynomial` 113.2° HFOV vs GDC-rectified 544×448 104.6° HFOV = 92.4% HFOV retained)

## Phase 2 — Reference Quality Ground Truth (RTX 5090 + VIO)
- [x] Run full-precision `xLens-small` (FP32, rectified AND exact K1 fisheye `cam_type=0`) on RTX 5090 (`/tmp/gpu-5090.lock`) on 10 K1 daytime frames
- [x] Run `LiteAnyStereo V2` (`S`, `M`, `L`, `H`), `Fast-FoundationStereo`, `BANet-2D`, and OpenCV `StereoSGBM` on RTX 5090 / x86 on the exact same 10 K1 frames
- [x] Extract `slam-rs` bundle-adjusted 3D VIO landmarks (653 obs across 9 frames of `daytime_k1.clip`) and compute metric depth accuracy (`abs-rel`, median cm error, scale ratio, `δ<1.25`)
- [x] Complete & audit Astra Worker 1 ONNX survey (13 verified FP32 opset-17 graphs in `/home/pablo/work/k1-stereo/onnx/`, commit `d351c88d9`)

## Phase 3 — Runtime Investigation & Architecture Decision
- [x] Read ALL mandatory Mojo context: `/home/pablo/data/modular-skills/` (`mojo-syntax`, `idiomatic-mojo.md`, `mojo-gpu-fundamentals`, `mojo-python-interop`, `profile-model`), `/home/pablo/data/modular-main/` (`Target/lib/DriverPlugin`, `REVIEW.md`), `/home/pablo/data/slam-10x/LEAD-B-MOJO-CAP-B.md`, `lead-b/REPORT.md`, and `slam-rs/speed10x-mojo-cap-b` (`mojo2vk.py` SPIR-V route)
- [x] Design 100% 4D HTP-v73-friendly ONNX export for `LiteAnyStereo V2 S` (4D correlation volume + frozen 3×3 Conv2d upsample + decomposed `InstanceNorm2d`, verified `< 7.5e-5` max abs diff vs PyTorch)
- [x] Benchmark all runtimes on K1: QNN HTP v73 (W8A8+CLE, W8A8+CLE+out16, W8A16, Native FP16) vs QNN GPU (Adreno OpenCL FP16) vs audited Astra 3 Rust/wgpu Vulkan Census (Adreno 740) vs CPU OpenCV SGBM/BM vs K1 Built-In X5 `StereoNet-V1.bin`
- [x] Audit & verify Astra Worker 2 native C++17 aarch64 QNN runner (`k1_stereo_qnn` v1 `64f26f2d1`, v2 `224c10602` NEON+`--pipeline` 100.0% bit-exact, v3 `5e9b07df4` NV12 `--color` + U8 resize NEON, 7/7 tests PASS)
- [x] Audit & verify Astra Worker 3 Rust/wgpu Vulkan stereo matcher (`k1_stereo_wgpu` `f89cc59c8`; verified Adreno 740 vs 5090 parity `7.6e-6` max diff)

## Phase 4 — Model Compilation, Quantization & On-Device 60 fps Optimization
- [x] Compile, inspect (`qnn-context-binary-utility`: 0 spill-fill on all 8 contexts), & measure QNN HTP v73 context binaries (`LAS2-S` 544×448 W8A8 pct999+CLE = **67.72 fps**, 544×448 W8A8 pct9995+CLE+out16 = **63.11 fps**, 320×256 Native FP16 = **77.57 fps**, 352×288 Native FP16 = 56.48 fps, 384×320 Native FP16 = 46.63 fps, 384×320 W8A16 = 52.61 fps, 544×448 W8A16 = 32.8 fps)
- [x] Verify pixel-level depth quality & VIO metric alignment on K1 dumps (vs 5090 FFS, 5090 LAS2-S FP32, and 653 VIO landmarks)
- [x] Evaluate native fisheye vs rectified stereo images (decoded K1 rational_polynomial 113.2° HFOV vs X5 GDC 104.6° HFOV; xLens fisheye 66.7 cm vs rectified 38.6 cm vs LAS2-S rectified 4.7–8.2 cm)
- [x] Complete K1 21:18 hang forensics & tighten `k1_guard_run.py` to 97°C CPU / 92°C GPU

## Phase 5 — Concurrent Stereo Depth + `slam-rs` GPU Lane on K1
- [x] Concurrent Replay A1 (`daytime_k1.clip`, 100% overlapped with 3× 668-frame `k1-slam-rs` GPU passes): **`60.44 fps`** full 544×448 (`pct9995+CLE+out16`, `96.1% δ<1.25` vs FP32, `8.21 cm` VIO) + SLAM **`176–223 Hz` (`2.518 mm` drift, 0 resets)**, CPU peak 96.2°C, GPU peak 86.8°C
- [x] Concurrent Replay A2 (`pct999+CLE`): **`60.62 fps`** full 544×448 + SLAM **`142–229 Hz` (`2.518 mm` drift)**, CPU peak 95.8°C, GPU peak 87.2°C
- [x] Concurrent LIVE 60 fps X5 Camera B2 (15s, `192.168.127.10:7654`, 100% overlapped with `k1-slam-rs` GPU lane): **`59.97 fps`** (**`902/902` frames, `0` dropped!**) at full 544×448 (`infer_p50=15.13 ms, p95=16.46 ms`), CPU peak 95.4°C, GPU peak 87.2°C
- [x] Measure K1 Built-In X5 stereo depth (`StereoNet-V1.bin`) WITHOUT touching `cam_stream.service`: `19.0 fps` / `158 ms p50` stock log (`48.25 ms` raw BPU), `7.40 cm` VIO / `0.1513` VIO abs-rel / blocky walls on exact 10 daytime frames

## Phase 6 — Package Architecture, Rerun Artifacts, Verification & Final Deliverables
- [x] Write `ARCHITECTURE.md` and page-agent JSON schemas (`results/status.json`, `results/budget.json`, `results/approaches.json`, `results/decision.json`, `results/metric_*.json`)
- [x] Generate synchronized, compacted Rerun `.rrd` (`media/k1_stereo_vio_metric.rrd`, 24 MB, `rerun rrd optimize`d) with 5 depth streams (K1 HTP 60 fps, K1 Built-In 19 fps, 5090 LAS2-S, 5090 xLens-S, 5090 FFS) + RGB + 2D/3D VIO landmarks
- [x] Implement, audit (Astra 4 `bfdeef9002` + Astra 2 `5e9b07df4` + Astra 5 V4.1 `ed25ce279` + Astra 6 `5d978c318`), register (`pixi.toml`, `pyrefly.toml`, `.gitignore`, `pixi.lock`), and gate-verify **`packages/k1-stereo/`**: `k1-stereo-dev gate` **PASS** (24/24 pytest-beartype incl. `ZipStereo`, ruff, pyrefly 0 errors, vulture), `ci` **PASS** (493/493 ci/tests, ruff, `pixi lock --check`), C++17 `make test` **11/11 + 4/4 chain PASS**
- [x] Archive raw K1 & gate run logs in `logs/` and cite every log path in `REPORT.md`

## Phase 7 — Branch A (Quality) & Branch B (Speed >=120 fps / Power Saver) — Off-Robot Only Since 22:47 CST
> **22:49 CST COORDINATOR STOP ORDER:** K1 (`192.168.1.86`) dropped off LAN during `task-1135` (`ZipStereo-M 768x640` concurrent burst). ZERO K1/X5 access allowed for the rest of tonight. All remaining work runs strictly off-robot (`dgx-spark` GB10, RTX 5090 under `/tmp/gpu-5090.lock`, QNN v2.28 x86 HTP bit-accurate simulator).

- [x] Profile & optimize Pablo's `ZipDepthPrompt` (`pablovela5620/zipdepth-promptda`) on K1 HTP v73: **6.49× speedup (`59.33 ms -> 9.15 ms` = `109.3 FPS` raw HTP)** by eliminating strided `Slice(step=4)` (`75.6%` of cycles) + moving ImageNet norm & Sigmoid to CPU LUT; prove 10-frame equivalence on x86 HTP sim (`results/zdp_graph_rewrite_equivalence.json`: `0.0215 m` vs FP32, `15.95 cm` vs `16.28 cm` VIO)
- [x] Build & benchmark `QARepBlock` ZipDepth-inspired stereo models on real K1 HTP v73 (`logs/task-1070`, `1082`, `1108`):
  - `ZipStereo-S` (`0.15M`, `580 KB` W8A8): **`256.66 FPS` standalone (`3.35 ms`), `236.69 FPS` concurrent w/ SLAM (`215.7 Hz`), `7.74 ms` (`46%` duty) in `power_saver` SVS @ 60 fps paced w/ SLAM `256–289 Hz`**; Native FP16 **`79.12 FPS` (`11.96 ms`)**
  - `ZipStereo-M` (`1.46M`, 72 pretrained `ZipDepth-base` encoder tensors, `1.98 MB` W8A8): **`118.76 FPS` standalone (`5.77 ms` = `173 FPS` HTP), `103.84 FPS` concurrent w/ SLAM (`154–272 Hz`), `9.93 ms` (`59%` duty) in `power_saver` @ 60 fps**; `768×640` 10-frame probe **`11.72 ms` (`85.3 FPS` HTP)**
- [x] Prove `LAS2-S` graph-rewrite equivalence (`Original` vs `Batched` `8e-5 px` vs `NoNorm+Batched` `2e-4 px` vs W8A8 HTP sim) in `results/las2s_graph_rewrite_equivalence.json`
- [x] Precompute **2,216 zero-leakage TartanAir-v2 `Fast-FoundationStereo` teacher shards** (ZERO K1 frames in training!) and launch 5-model distillation + W8A8 QAT suite on **`dgx-spark` GB10** (`494 GB` free)
- [x] Compile & x86-HTP-eval `[1/5]` K1-adapted `ZipDepthPrompt v3` (`6.96 MB`, `0` spill): `14.14 cm` VIO / `92.56%` FFS δ<1.25 w/ HTP 320 prompt (`18.35 cm` / `68.7%` sparse VIO) -> proves true stereo (`6.89 cm`) beats prompted mono by `2.05×` when stereo cameras are available
- [x] Compile & x86-HTP-eval `LAS2-S BN-QAT (ep4)` (`8.76 MB`, `0` spill): **`95.29%` FFS δ<1.25 (beats 5090 FP32 `94.21%`!), `6.89 cm` VIO, `0.9859×` scale** on `daytime_k1` — AND caught via independent second-clip check (`k1_stand_75s.k1clip`, `results/eval_stand75_crossclip_zeroshot.json`) + `384×320` check that replacing `InstanceNorm2d -> BatchNorm2d` loses lighting/resolution invariance (`86.5%` vs `93.3%` on `stand75`)!
- [x] Harvest & x86-HTP-eval ALL 5 `dgx-spark` models (`ZipDepthPrompt K1`, `ZipStereo-M QAT ep25` `15.86 cm` w/ zero quant loss, `ZipStereo-S FP16 ep19` `11.85 cm` & `QAT ep25` `15.75 cm`, `LAS2-S BN-QAT ep8` **`5.10 cm` VIO / `95.60%` FFS δ<1.25**, `LAS2-S IN-QAT ep8` **`5.68 cm` VIO / `88.51%` VIO δ<1.25**) + 2-stage chained `LAS2-S 256 -> ZipDepthPrompt v3` (`15.81 cm`, rejected vs 1-stage stereo)
- [x] **Branch A+B Quantization Breakthrough (`build_head16_noclip_overrides()` shipped in `packages/k1-stereo/`):** upgrading ONLY 12 tiny post-`cost_agg` head tensors (`<0.5%` FLOPs) to 16-bit with explicit non-clipping `[0, 1]` softmax & `[0, 128 px]` disparity bounds (zero retraining, 100% zero-K1 TartanAir-20 cal, `InstanceNorm2d` preserved, `Mul+ReduceSum` avoiding int8 Conv1x1 weight drift) hit **`5.44 cm` VIO (`0.9934×` scale, `88.67%` VIO δ<1.25, `96.64%` vs 5090 FP32, `94.11%` vs FFS)** at `544×448` (`9.12 MB`, `0` spill), **`6.83 cm`** at `448×352`, and **`8.17 cm`** at `384×320` (`~120 fps` class), unclipped down to `11.3 cm` (`33.89 px` on `stand75`)!
- [x] Regenerate & pixel-verify hero comparison PNG (`media/depth_hero_comparison_5090_xlens_htp_adreno_frame150.png`), Pareto+concurrency PNG (`media/k1_runtime_and_concurrent_summary.png`), 7-stream compacted `.rrd` (`media/k1_stereo_vio_metric.rrd`, `33.45 MB`, `rerun rrd optimize`d), final `REPORT.md`, `results/*.json`, and pass ALL gates (`k1-stereo-dev gate` 26/26, `ci` 493/493, C++17 `make test` 11/11 + 4/4) with `>= 75 GB` free on `pablo-dl-server`
