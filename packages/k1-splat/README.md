# K1 splat

The Rust core contains an Adreno 740 burst governor. Python provides a matching
budget calculator, camera references, and a Tyro wrapper for the Rust CLI.
The Rust CLI supports `inspect`, `train`, `live`, `eval`, and `bench-step`.

## Train and benchmark

```sh
k1-splat train --dataset /path/to/dataset --preset balanced --photometric \
  --thermal-duty 0.2 --output-json training.json
k1-splat bench-step --dataset /path/to/dataset --gaussians 10000,25000 \
  --steps 20 --warmup 5 --preset ultrafast --output-json steps.json
```

| Preset | SH degree | Pixel density | Half-resolution prep | Morton order |
| --- | --- | --- | --- | --- |
| No preset | 1 | 1 | Off | Off |
| `quality` | 3 | 1 | Off | Off |
| `balanced` | 1 | 0.5 | On | On |
| `ultrafast` or `k1-mobile` | 0 | 0.25 | On | On |

Training defaults to an SSIM loss weight of 0.2. Explicit training options
override the preset, including `--morton=false` and `--pyramid=false`.
Only holdout frames contribute to quality scores. With `--photometric`,
training fits per-view exposure and a shared vignette. Holdout evaluation
uses only the vignette. A PLY exports only the splats, so standalone
`eval` renders without calibration.

The benchmark uses training views at full resolution. Each count starts
with fresh Adam state. Timings exclude warmup and include GPU synchronization.
The intersection count averages five renders after the timed steps.

## Inspect a dataset

Run from this directory with the Python package on the import path. Supply the
path to a compiled binary or put `k1-splat` on PATH.

```sh
PYTHONPATH=. python tools/run_splat.py --dataset /path/to/dataset \
  --binary /path/to/k1-splat --report ../../results/runs.json
```

The dataset directory must contain `manifest.json`. The wrapper streams the
binary's output and propagates failures. The optional `--report` checks an
existing JSON array of `RunMetricsReport` records after the command exits.
Use explicit nulls for unscored PSNR, SSIM and LPIPS. The wrapper never writes
the run history. The dev environment name is `k1-splat-dev` once registered.

## Schedule GPU work

The K1 stereo-depth report measured about 83°C idle and 86.8–87.2°C with
SLAM and HTP stereo. Sustained full GPU load reached the 92°C abort threshold
in 1.3–3.0 seconds. Keep CPU cores 4 and 5 free for Booster services.
This package sets no CPU affinity.

| GPU sample | State | Splat budget per 1,000 ms by default |
| --- | --- | --- |
| Below 87.5°C | Normal | 200 ms, up to 25,000 Gaussians |
| 87.5°C to below 89.5°C | Throttled | Half the normal budget, capped at 80 ms |
| 89.5°C or above, missing or nonfinite | Deferred | Zero steps until below 87.0°C |

The CLI enables scheduling with `--thermal-duty`. On a host without a readable
GPU zone it simulates 84°C for duty accounting. This fallback cannot detect
overheating. The following instructions describe the governor API.

1. Keep one `ThermalGovernor` across keyframes. Call
   `governor.update(read_gpu_temp_c(&[]))` before each step. The reader
   takes the hottest matching GPU zone. Pass exact type names to override
   the defaults. Use `read_gpu_temp_at` for a different sysfs root.
2. Limit the live map to `governor.max_gaussians()`. Supply a measured step
   latency to `allowed_steps_in_burst(last_step_ms)`. If the result is zero,
   submit no work. A step longer than the whole budget cannot run in that window.
3. After **each** GPU completion, call `record_step(elapsed)` with the actual
   duration including synchronization. Recheck the sample and remaining budget
   before the next submission. A slower step can overrun the estimate.
4. End each burst with `sleep_for_cooldown()` on the training thread, or await
   `cooldown_duration()` and call `record_idle(elapsed)`. A partial sleep blocks
   work until the window ends. An overrun extends the period to repay excess GPU
   time. While deferred, wait between sensor polls even after cooldown expires.

Python uses the same calls with durations in milliseconds and `cooldown_ms()`.
These limits apply to splat work over complete burst and cooldown periods.
They cannot preempt an in-flight kernel or limit other GPU clients.

## Calibration

`k1_splat.calib.load_x5_calib(path)` reads the 490-byte X5 payload, its
498-byte TCP packet, or a JSON serialization of `CalibPayload`. Use
`project(camera, points)` with float64 right-down-forward points and positive
depth. `solid_angle_sr(camera)` estimates forward coverage in steradians
by sampling equal areas on the hemisphere.

Store RT8 in OpenCV order `k1 k2 p1 p2 k3 k4 k5 k6`. Only use
`camera.brush_dist` at the Brush boundary, where the tangential pair comes last.
KB4 uses four angle coefficients and pinhole uses none.

## Estimate Adreno throughput

Call `k1_splat.budget.scaling_table(path, hosts)` with a runs.json path and
a mapping from each exact machine name to `GpuBudgetModel(gpu_tflops, mem_bw_gbps)`.
Supply the measured hardware characteristics for each RTX 5090, RTX 3060,
GB10 or M4 configuration. Each source run yields three rows in ascending
Gaussian count (10k, 25k, 50k).

For a run at N Gaussians, estimated milliseconds at M equal measured
milliseconds times M/N times the larger of FP32 TFLOPS/3.4 and memory
bandwidth in GB/s divided by 67. The three rates divide 100, 150 and 200 ms
by step latency for 10%, 15% and 20% duty. These continuous averages assume
fixed resolution and linear cost. Whole-step limits, shared memory contention
and thermal deferral can lower realized rates. The 50k projection exceeds
the default live map limit.

## Sensor calibration and holdout poses

For a wide-angle camera, use `--mask-path lens_mask.png` to exclude the hood
(black pixels) from training. To model attenuation near the rim, enable
`--ppisp-rim-falloff`. On colour cameras, `--ppisp-full` combines this with
exposure, chromatic vignetting, white balance and camera response.
Add `--ppisp-controller` to predict exposure and white balance from the
rendered view at evaluation time.

The EuRoC comparison uses two sets of evaluation poses. First, align the
reference trajectory to the SLAM map with a position-only similarity fit.
For the separate hand-eye evaluation, use only paired training rotations
in that common frame. Project the sum of `R_refᵀ R_slam` onto SO(3) to get
one fixed rotation. Right-multiply each aligned reference orientation by
that rotation and keep its position unchanged. Prepare these poses before
evaluation. The CLI reads `world_T_cam` from the manifest. No holdout image
or pose contributes to the hand-eye fit.

## Replay a K1 exoego:v2 recording

Run the Python tools from the repository root in `simplecv-dev`, which
provides Rerun, OpenCV and PyAV. Use `--depth-source logged` for CPU decoding
of the recorded depth stream. The default LAS2-S path needs `monoprior`.
Start the canonical viewer with a gRPC server and set `viewer` to its proxy URL.

```sh
viewer=rerun+http://127.0.0.1:9879/proxy
export PYTHONPATH=packages/k1-splat
python packages/k1-splat/tools/adapt_exoego_rrd.py \
  --rrd-path input.rrd --out-dir replay --depth-source logged
python packages/k1-splat/tools/send_live_blueprint.py --connect-url "$viewer"
k1-splat live --dataset replay --use-timestamps --connect-rrd "$viewer" \
  --snapshot-every-secs 1 --log-depth false --z-up true
```

The viewer shows the growing SOG map, left camera and training metrics.
Add `--out-rrd replay.rrd` to save the same stream while viewing it.
