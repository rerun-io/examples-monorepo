# K1 Real-Time Stereo Gaussian Splatting SLAM — Architecture

## Pipeline Stages (Stipple v2 + PERF-GS on Brush / wgpu, Zero CUDA)

```
+---------------------------------------------------------------------------------+
| 1. Sensor & Front-End Inputs (60 fps Proven on Booster K1)                      |
|   • Horizon X5 Camera: Hardware GDC-Rectified 544x448 pinhole (104.6° HFOV =    |
|     92.4% raw HFOV, 5.7x fewer pixels; on-robot default) OR Raw 1280x1088 RT8   |
|     (113.2° HFOV, 1.26x sr) / TUM-VI KB4 fisheye (153.8° HFOV, 2.04x sr)        |
|   • Lane A [Adreno 740 Vulkan + Big Cores 3,6,7]: slam-rs VI-SLAM               |
|     -> 6-DoF keyframe poses, landmarks, rigid loop-closure pose updates         |
|   • Lane B [Hexagon HTP v73 NPU + Little Cores 0,1,2]: k1_stereo_qnn (LAS2-S)   |
|     -> 60 fps 544x448 metric stereo depth Z(u,v) (zero GPU load; 33.94 dB map)  |
+---------------------------------------------------------------------------------+
                                        |
                                        v  Async Keyframe Pool (Non-Blocking)
+---------------------------------------------------------------------------------+
| 2. Orchestrator & K1 Adreno 740 Thermal Governor (k1-splat-core, Rust)          |
|   • Batching: 8-frame batches -> 4 farthest-apart anchors + 4 supervision views |
|   • ThermalGovernor (/sys/class/thermal/thermal_zone*):                         |
|     - <87.5°C Normal (<=20% GPU duty) | 87.5-89.5°C Throttled (<=8% duty)       |
|     - >=89.5°C Deferred (0 steps until <87.0°C hysteresis); cores {4,5} free    |
|   • Loop Closure: apply_anchor_pose_update moves Gaussians by T_new * T_old^-1  |
+---------------------------------------------------------------------------------+
                                        |
                                        v
+---------------------------------------------------------------------------------+
| 3. Incremental Brush Trainer (Patched Brush 1388f74c, CubeCL/wgpu, Zero CUDA)   |
|   • Camera Projection: Pinhole | KB4 Fisheye | Patched RT8 (25/25 K1 corners,   |
|     0.0087 px centroid err, 0.176% corner gradient err — fixed 2 upstream bugs) |
|   • Depth Seeding: 0.5x prep burst -> render-error/alpha map -> back-project    |
|     LAS2-S metric depth -> CPU voxel occupancy dedup (0.05 m) -> anchor IDs     |
|   • PERF-GS Fast Training:                                                      |
|     - Pure-Rust 64-slice STBN mask (25%/50% px, single-pass 11x11 SSIM context) |
|     - Compacted nonzero-pixel backward rasterizer (+ count==0 tile early-exit)  |
|     - 30-bit Morton Z-order splat+moment+anchor reordering after budget prune   |
|     - Presets: quality (SH3/100%), balanced (SH1/50%), k1-mobile (SH0/25%/25k)  |
|   • Sensor-Aware Calibration (Stipple v2): online shared radial vignette V(r)   |
|     + per-train-view affine exposure (a_i, b_i) w/ Huber reg (+0.62 dB KB4)     |
+---------------------------------------------------------------------------------+
                                        |
                                        v
+---------------------------------------------------------------------------------+
| 4. Live Rerun Visualization & Strict Holdout Evaluation                         |
|   • Streams live GaussianSplats3D, Transform3D poses, LAS2-S DepthImage, RGB &  |
|     scalars -> compacted .rrd (rerun rrd optimize: -77% chunk count)            |
|   • Strict FrameSplit::Holdout-only eval: PSNR, 11x11 SSIM, Brush VGG LPIPS     |
+---------------------------------------------------------------------------------+
```
