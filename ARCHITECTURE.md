# K1 Real-Time Stereo Gaussian Splatting SLAM — Architecture

## Pipeline Stages (Stipple v2 + PERF-GS on Brush / wgpu)

```
+---------------------------------------------------------------------------------+
| 1. Sensor & Front-End Inputs (Already Proven on K1 at 60 fps)                   |
|   • Horizon X5 Camera: Raw 1280x1088 RT8 fisheye (113.2° HFOV) OR Hardware GDC  |
|     Rectified 544x448 pinhole (104.6° HFOV, fx=fy=207.543, B=69.824 mm)         |
|   • Lane A [Adreno 740 Vulkan + Big Cores 3,6,7]: slam-rs VI-SLAM               |
|     -> 6-DoF keyframe poses, landmark covisibility, loop-closure pose updates   |
|   • Lane B [Hexagon HTP v73 NPU + Little Cores 0,1,2]: k1_stereo_qnn (LAS2-S)   |
|     -> 60 fps 544x448 metric stereo depth Z(u,v) (zero GPU load!)               |
+---------------------------------------------------------------------------------+
                                        |
                                        v  Async Keyframe Pool (Non-Blocking)
+---------------------------------------------------------------------------------+
| 2. Keyframe Orchestrator & K1 Thermal Governor (k1-splat-core, Rust)            |
|   • Selects batches: up to K anchor frames (max spatial spread) + covisible     |
|     supervision-only non-anchor frames (motion-blur filtered)                   |
|   • K1 Duty-Cycle / Thermal Governor: checks GPU thermal zone (<88°C run,       |
|     88-90°C throttle burst, >=90°C defer); caps GPU burst duty cycle <= 15-25%  |
|   • Rigid pose update handler: moves each Gaussian by T_new * T_old^-1 of its   |
|     seeding anchor on slam-rs loop closure                                      |
+---------------------------------------------------------------------------------+
                                        |
                                        v
+---------------------------------------------------------------------------------+
| 3. Incremental Brush Trainer (Rust + wgpu/CubeCL, Zero CUDA)                    |
|   • Camera Projection: Pinhole | KB4 Fisheye | RT8 Rational-Polynomial (K1 raw) |
|     with analytic Jacobians + Hessians (Brush native shaders)                   |
|   • Seeding: Preparatory pyramid burst -> render-error seeding map -> back-     |
|     project LAS2-S metric depth -> CPU voxel occupancy dedup (0.05-0.10 m)      |
|   • Fast Training (PERF-GS + FastGS/Faster-GS):                                 |
|     - STBN / R2 sparse pixel backward mask (25-50% px, 4x grad scale, full SSIM)|
|     - Morton Z-order Gaussian spatial reordering after refine/seeding           |
|     - Coarse-to-fine pyramid (0.25 -> 0.5 -> 1.0) + SH-0/1 mobile mode          |
|     - Bounded map size B (15k-50k K1 / 100k desktop) + importance/opacity prune |
|   • Sensor-Aware Loss (Stipple v2):                                             |
|     L = (1-λs)L1 + λs*L_SSIM + λd*L_inv_depth + λn*L_aniso + L_exp_vignette     |
+---------------------------------------------------------------------------------+
                                        |
                                        v
+---------------------------------------------------------------------------------+
| 4. Live Visualization & Evaluation (Rerun .rrd + Held-Out Metrics)              |
|   • Streams live GaussianSplats3D, camera poses, stereo depth, RGB & scalars    |
|     to compacted Rerun .rrd (rerun rrd optimize)                                |
|   • Evaluates held-out frames ONLY: PSNR, SSIM, LPIPS, FOV coverage, ms/step    |
+---------------------------------------------------------------------------------+
```
