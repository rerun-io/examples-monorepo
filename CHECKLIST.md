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
- [x] Implement, audit (Astra 4 `bfdeef9002` + Astra 2 `5e9b07df4`), register (`pixi.toml`, `pyrefly.toml`, `.gitignore`, `pixi.lock`), and gate-verify **`packages/k1-stereo/`**: `k1-stereo-dev gate` **PASS** (23/23 pytest-beartype, ruff, pyrefly, vulture), `ci` **PASS** (493/493 ci/tests, ruff, `pixi lock --check`), C++17 `make test` **7/7 PASS**
- [x] Clean up temporary files on K1 (`3.2 GB` free, `< 1 MB` left, `~/k1diag` active) and `pablo-dl-server` (`69 GB` free >= `60 GB` floor)
- [x] Commit final `REPORT.md`, `ARCHITECTURE.md`, `CHECKLIST.md`, `results/`, `media/`, and `packages/k1-stereo/` on local branch `k1/stereo-depth-60fps` (NO push, NO PR)
