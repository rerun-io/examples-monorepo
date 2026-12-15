# K1 Concurrent 60 fps Stereo Depth + VIO SLAM — Architecture

## End-to-End Heterogeneous Pipeline (Booster K1, QCS8550 + X5 Camera Board)

```
+---------------------------------------------------------------------------------+
| Horizon X5 Camera Board (192.168.127.10) — Zero QCS8550 Compute Cost            |
|  Dual 1280x1088 wide-angle sensors (113.2 deg HFOV, B = 69.824 mm)              |
|    -> Hardware GDC Rectification (544x448 pinhole, fx=fy=207.543, 104.6 deg     |
|       HFOV = 92.4% of raw HFOV, 98.1% of raw VFOV)                              |
|    -> TCP stream (port 7654): 60.00 fps rectified NV12 stereo pairs (~14 us     |
|       left-right skew) + 490-byte CalibPayload header                           |
+---------------------------------------------------------------------------------+
                                        |
                                        v  1000BASE-T / local link (60.00 fps)
+---------------------------------------------------------------------------------+
| Qualcomm QCS8550 Main SoC (Heterogeneous 3-Lane Partition, Cores 4-5 Untouched) |
|                                                                                 |
|  [RESERVED] CPU Cores {4, 5}: Booster real-time robot services (NEVER pinned)   |
|                                                                                 |
|  [LANE A — VIO SLAM: k1-slam-rs]                                                |
|    • Input: 544x448 rectified luma (via X5 TCP or --tee-listen 127.0.0.1:7655)  |
|             + IMU UDP packets                                                   |
|    • Adreno 740 Vulkan GPU: packed-u8 image pyramid + fused FAST/KLT frontend   |
|      (p50 = 2.1–2.9 ms/frame)                                                   |
|    • CPU Big Cores {3, 6, 7}: keyframe VIO estimator & bundle adjustment        |
|      -> 125–229 Hz sustained concurrently (2.52 mm drift, 645/646 tracked)      |
|                                                                                 |
|  [LANE B — METRIC STEREO DEPTH: k1_stereo_qnn V4.1 (--pipeline)]                |
|    • CPU Little Cores {0, 1, 2} (2 OpenMP threads, overlapped double-buffer):   |
|        Stage 1 (Pack): NEON luma->RGB triplet + 256x3 QNN quant LUT             |
|        (0.98 ms p50; V4.1 LUT cuts ImageNet pack 5x to ~0.13 ms host)           |
|    • Hexagon HTP v73 NPU (separate silicon, nspss idle 76–80 C, QNN v2.28):     |
|        Stage 2 (Infer — 2 Deployed Operating Modes):                            |
|          [Mode A — Max Metric Quality @ 60 fps]                                 |
|            4D-rewritten LiteAnyStereo V2 S (6.04M, pure 2D FasterNet, zero      |
|            Conv3d, InstanceNorm2d preserved, Mul+ReduceSum soft-argmin):        |
|            - K1 HW Verified Live 60 fps: 544x448 W8A8 pct999+CLE                |
|              (15.13 ms p50, 16.46 p95, 59.97 fps, 0 drops / 902 frames)         |
|            - K1 HW Verified Replay: 544x448 W8A8 pct9995+CLE+out16              |
|              (15.22 ms p50, 60.44 fps, 96.1% d<1.25 vs FP32, 8.21 cm VIO)       |
|            - Branch A Zero-K1 Champion (HTP v73 x86 sim verified, ready for K1):|
|              544x448 W8A8 + selective head16 [0..128 px] (only 12 post-agg      |
|              head tensors <0.5% FLOPs in uint16, zero K1 calibration frames)    |
|              -> 5.44 cm VIO (0.9934x scale), 96.64% vs FP32, 88.57% unseen clip |
|            - Branch B Multi-Res (head16 [0..128 px], HTP sim):                  |
|              448x352 = 6.83 cm VIO (~95 fps tier); 384x320 = 8.17 cm (~120 fps) |
|          [Mode B — Ultra-Fast >=104-237 fps / Low-Power SVS @ 60 fps]           |
|            ZipStereo-S (0.15M, 580 KB) / ZipStereo-M (1.46M, 1.98 MB)           |
|            (ZipDepth QARepBlock encoder + 2D cost volume, zero Conv3d):         |
|            - K1 HW Verified Concurrent: ZipStereo-S = 236.7 fps (3.35 ms),      |
|              ZipStereo-M = 103.8 fps concurrent / 173 fps raw HTP (5.77 ms)     |
|            - K1 HW Verified power_saver (SVS @ 60 fps paced):                   |
|              ZipStereo-S = 7.74 ms (46% NPU duty); ZipStereo-M = 9.93 ms (59%)  |
|            - ZipStereo-S Native FP16 = 79.1 fps K1 HW, 11.85 cm VIO (1.008x)    |
|    • CPU Little Cores {0, 1, 2} (overlapped):                                   |
|        Stage 3 (Unpack): 1-pass LUT disparity->metric depth Z = (fx*B)/d        |
|        (1.13 ms p50; hidden behind HTP execution of frame i+1)                  |
+---------------------------------------------------------------------------------+
                                        |
                                        v
+---------------------------------------------------------------------------------+
| Outputs (Synchronized to Left Rectified Pinhole Camera Frame)                   |
|  • 544x448 float32 metric depth map (meters, 100% valid pixels, 60.0 fps)       |
|  • 6-DoF VIO camera poses + sparse bundle-adjusted 3D landmarks (0.993x         |
|    scale agreement; 5.44 cm median VIO error with head16 vs 8.21 cm Hour-1)     |
+---------------------------------------------------------------------------------+
```

## Why This Architecture Works Where Others Fail

| Stage / Choice | Decision | Measured Hardware Basis |
|---|---|---|
| **Input Geometry** | X5 hardware-rectified `544×448` pinhole | Preserves **92.4% HFOV (104.6°)** & **98.1% VFOV (94.4°)** at zero QCS8550 compute cost; exact baseline `B = 69.824 mm` enables 1D horizontal disparity matching. |
| **Stereo Model** | `LiteAnyStereo V2 S` (6.04M, 4D-rewritten ONNX) | Pure 2D FasterNet (zero Conv3d, zero transformers). `4.7 cm` VIO error on 5090 (`1.000x` scale) vs `38.6–66.7 cm` for `xLens-small` (which normalizes camera translation away). |
| **Compute Unit** | **Hexagon HTP v73 NPU** (`QNN v2.28`) | Separate silicon from Adreno 740 (`nspss` 76–80°C vs `gpuss` 83°C). Both Adreno 740 Vulkan (`k1_stereo_wgpu`) and QNN GPU OpenCL (`LAS2-S`) trip the **92.3°C GPU thermal abort in <3 s alone** and contend with `slam-rs`. |
| **Host/Runtime** | Standalone C++17 `k1_stereo_qnn` (NEON + `--pipeline`) | `pre_p50 = 0.98 ms`, `post_p50 = 1.13 ms`, double-buffered behind HTP execution; built with `--build-id=sha1`, max `GLIBC_2.34`, zero RPATH. |
| **Monorepo Package** | Dedicated `packages/k1-stereo/` (implemented & gate-verified) | Separates QNN 4D export ops, calibration, quantization config, offline metric eval (`k1_stereo/`), and C++17 aarch64 runtime (`runtime/k1_stereo_qnn/`) from `packages/monoprior` (PyTorch/CUDA) and `packages/slam-rs` (Rust VIO). |
| **vs K1 Built-In Stereo** | Replaces X5 `StereoNet-V1.bin` (`19.0 fps`, `158 ms` latency) | Stock `hobot_stereonet` saturates 100% of X5 BPU (`48.25 ms` raw BPU), produces blocky walls (`0.151` VIO abs-rel), and blocks 60 fps `cam_stream` needed by `k1-slam-rs`. |
