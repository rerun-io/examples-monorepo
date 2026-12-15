## Summary

Adds `packages/k1-stereo/` for real-time 60 fps metric stereo depth on the Booster K1's Qualcomm QCS8550 Hexagon HTP v73 NPU running concurrently with `k1-slam-rs` on the Adreno 740 Vulkan GPU:

- **HTP-safe 4D stereo export & quantization (`k1_stereo/`):** `replace_instance_norms`, `CorrelationVolume4D`, `ContextUpsample3x3Conv`, `build_head16_noclip_overrides` (12 lightweight post-aggregation head tensors pinned to `uint16 [0..128 px]`), `ZipStereo` / `ZipStereoM` (`QARepBlock` + 2D cost volume), `K1CLIP01` / X5 `CalibPayload` decoding, offline dense + VIO landmark evaluation (`tools/eval_depth.py`), QNN HTP config generator (`tools/make_qnn_configs.py`), and the K1 thermal/transfer safe-run harness (`tools/k1_safe_harness.py`).
- **Standalone C++17 aarch64 QNN runtime V4.1 (`runtime/k1_stereo_qnn/`):** double-buffered `--pipeline`, NEON + 256×3 ImageNet LUT packing, `--tee-listen` TCP fan-out for concurrent `k1-slam-rs`, HTP power profiles (`burst`, `high`, `balanced`, `power_saver`), `--target-fps`, `--output-mode logits_sigmoid`, `--refine-context`, and GNU SHA-1 build-id (`GLIBC_2.34`, zero RPATH).
- **Workspace registration:** `pixi.toml` (`k1-stereo` / `k1-stereo-dev`, linux-only explicit platforms), `pyrefly.toml`, and `.gitignore`.

## Measured on Booster K1 Hardware (Before 22:47 CST Stop)

All runs below ran directly on QCS8550 Hexagon HTP v73 (`k1_stereo_qnn --pipeline`, cores `0,1,2`) concurrently with `k1-slam-rs` on Adreno 740 Vulkan GPU (cores `3,6,7`; cores `4,5` untouched; robot in damping):

| Configuration | Throughput (K1 HW) | Infer p50 / p95 | Quality (653 VIO / 5090 Ref) | Concurrent `k1-slam-rs` GPU | Peak CPU / GPU |
|---|---:|---:|---|---:|---:|
| `LAS2-S 544×448` W8A8 `pct999+CLE` (LIVE X5 15 s) | **59.97 fps** (`902/902`, 0 drops) | `15.13 / 16.46 ms` | `8.62 cm` VIO, `94.4%` vs FP32 | `125–229 Hz`, `2.52 mm` drift | `95.4 / 87.2 °C` |
| `LAS2-S 544×448` W8A8 `pct9995+CLE+out16` (replay) | **60.44 fps** (`668` fr) | `15.22 / 17.29 ms` | **`8.21 cm` VIO**, `96.1%` vs FP32 | `176–223 Hz`, `2.52 mm` drift | `96.2 / 86.8 °C` |
| `ZipStereo-S 544×448` W8A8 (burst / `power_saver`) | **236.69 fps** concurrent (`256.7` alone) | `3.35 ms` (`7.74 ms` SVS = 46% duty) | `15.75 cm` (v1 ep25) | `216–289 Hz`, `2.52 mm` drift | `95.4 / 86.0 °C` |
| `ZipStereo-M 544×448` W8A8 (burst / `power_saver`) | **103.84 fps** concurrent (`173` raw HTP) | `5.77 ms` (`9.93 ms` SVS = 59% duty) | `15.86 cm` (v1 ep25) | `154–272 Hz`, `2.52 mm` drift | `96.2 / 86.4 °C` |
| Baseline: K1 Built-In X5 `StereoNet-V1.bin` | `19.0 fps` (blocks 60 fps `cam_stream`) | `158 ms` e2e (`48.3 ms` BPU) | `7.40 cm` VIO (`0.151` abs-rel) | Mutually exclusive | `100%` X5 BPU |

## Emulated Quality & Profiler-Cycle Speed Estimates (Pending Morning K1 Safe-Run)

Quality below was measured in QNN v2.28 x86 HTP v73 bit-accurate simulation on `daytime_k1` (`653` VIO) and unseen brighter `k1_stand_75s`; per-frame NPU times are **estimates from profiler cycles** calibrated against the K1 HW `15.13 ms` anchor (`101.32B` cycles; `out16` anchor cross-check `15.28` vs `15.22 ms` = `+0.4%` error):

| Candidate (`per-channel + param_sqnr + CLE + head16 [0..128 px]`, `0` spill) | Est. NPU ms *(from profiler cycles)* | Est. Raw HTP FPS | `daytime_k1` VIO Med Err | vs 5090 FP32 / FFS δ<1.25 | Unseen `stand75` FFS δ<1.25 |
|---|---:|---:|---:|---:|---:|
| `LAS2-S 544×448` (`cal=unlabeled stand75`, zero-shot `daytime_k1`) | `15.21 ms` | `65.7` | **`4.88 cm`** (`0.995×`) | `97.35% / 94.00%` | `89.63%` |
| `LAS2-S 544×448` (`cal=ta20`, 100% zero-K1) | `15.27 ms` | `65.5` | **`5.24 cm`** (`0.996×`) | `97.29% / 94.61%` | `89.34%` |
| `LAS2-S 448×352` (`cal=ta20`, 100% zero-K1) | `9.92 ms` | `100.8` | **`5.98 cm`** (`0.989×`) | `95.52% / 92.23%` | `87.86%` |
| `LAS2-S 384×320` (`cal=ta20`, 100% zero-K1) | `8.11 ms` | `123.3` | **`7.07 cm`** (`0.985×`) | `94.64% / 92.14%` | `86.26%` |
| `ZipStereo-S V2 ep31` W8A8 (`0.67 MB`, same-family `3.35 ms` anchor) | `3.65 ms` | `274.0` | `12.42 cm` (`11.62 cm` FP16) | `44.69% / 44.01%` | `46.38%` |

## Rerun Pixel Evidence

- `media/k1_stereo_vio_metric.rrd` (`38.43 MB`, `rerun rrd optimize`d, `rerun rrd verify` clean): 7 synchronized metric depth streams (`uint16` mm, `meter=1000.0`, `depth_range=[200.0, 6000.0]`) + left/right RGB + `/world/vio/landmarks` 3D VIO points; verified visually via native Rerun `0.46.1` screenshot (full Turbo depth colormaps, zero 3D warnings).

## Gate Verification

- `pixi run -e k1-stereo-dev --frozen gate`: PASS (`ruff`, `pyrefly` 0 errors, `vulture`, `33/33` pytest-beartype)
- `pixi run -e ci --frozen ci`: PASS (repo `ruff`, `493/493` `ci/tests`, `pixi lock --check`)
- `packages/k1-stereo/runtime/k1_stereo_qnn` `make test`: PASS (`11/11` C++17 unit + `4/4` QNN CPU chain tests)

Gate: k1-stereo-dev gate on pablo-dl-server @ acdf37f56
