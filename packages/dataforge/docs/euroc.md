# EuRoC MAV (euroc)

ETH ASL's micro aerial vehicle benchmark: 11 sequences flown in a machine hall (MH_01-05) and a Vicon room (V1_01-03,
V2_01-03), each a hardware-synchronized stereo pair, a 200 Hz IMU and ground truth. dataforge converts the raw ASL tree
directly (`datasets/asl_euroc.py` over the shared `datasets/asl.py`, the path TUM-VI also takes); VSLAM-LAB's copy is not
used, because its `rgb.csv` pairs the two cameras by row count.

## Source

The ETH research collection's per-sequence zips (`<sequence>.zip`, the ASL format). Fetch them by hand and extract one
directory per sequence; `dataforge-download euroc` only checks the tree.

## Get the raw data

```bash
export DATAFORGE_RAW_ROOT=<raw tree>       # holds euroc/MH_01_easy/mav0/ ...; read in place, never written
export DATAFORGE_OUTPUT_ROOT=<rrd tree>
pixi run -e dataforge --frozen dataforge-download euroc
pixi run -e dataforge --frozen dataforge-convert --jobs 2 euroc                      # or: euroc --sequences V2_03_difficult MH_04_difficult
pixi run -e dataforge --frozen dataforge-register --catalog-url <catalog> euroc
```

Put both trees on fast storage: the conversion reads every PNG once (6-14 s a sequence on an RTX 5090, encode bound).

## Raw inventory

Per sequence, `mav0/`:

| path | content |
| --- | --- |
| `cam0/`, `cam1/` | `data.csv` + `data/<ns>.png`, 752x480 8-bit gray, 20 Hz; `sensor.yaml`: pinhole, radial-tangential (k1 k2 p1 p2), `T_BS` = body_T_cam |
| `imu0/` | `data.csv`: 200 Hz gyro (rad/s) + accel (m/s²), ADIS16448; `sensor.yaml`: `T_BS` identity (the body is the IMU), noise model |
| `state_groundtruth_estimate0/data.csv` | world_T_imu0 at 200 Hz, quaternion w first: ASL's batch fit of the tracker poses and the IMU |
| `leica0/` (MH) / `vicon0` + `pointcloud0` (V) | not converted: the raw tracker measurements the ground truth is fitted to, and the Vicon room's laser scan |

Stereo pairs: the cameras share stamps, but not every frame exists in both. MH_04_difficult drops 1 cam0 frame (2032
pairs), V1_02_medium 1 cam1 frame (1710), V2_03_difficult 1 cam0 and 415 cam1 frames (1921: cam0 runs at 10 Hz in
stretches from 21.4 s on); the other eight have the same stamps in both. Only frames both cameras took at the same stamp
are converted; the rest are counted in `property:capture:unpaired_cam0` / `unpaired_cam1`.

## Clocks

Every stream keeps the dataset's own nanosecond stamps (Unix epoch) on `video_time`, unshifted; `frame_index` is the stereo
pair number. The camera and IMU stamps share one clock (`ImuTimeShift.applied_ns` 0). The ground truth starts 0.9-2.4 s
after the first frame and ends about 1 s before the last; one span on every sequence (largest gap 5 ms).

## Layers and entities

Recording id `euroc__<sequence>`, one rig `rig_00` whose reference is `imu_00`:

- `base`: `cam_00`, `cam_01` (AV1 video, pinhole with Brown-Conrady k1 k2 p1 p2 and a zero tail, `camera_model`
  `pinhole-radtan8`, no validity radius), `imu_00` (gyro, accel), the capture properties;
- `gt`: world_T_imu0 on `rig_00`, the path, a trail a row per stereo pair, the `+z` world up, `property:gt:*` spans;
- `sensor_metadata`: `ImuCalibration` on `imu_00`, Basalt's EuRoC model (next section).

## Why Basalt's IMU noise, not sensor.yaml

The `sensor_metadata` layer carries Basalt's EuRoC noise model, not the one EuRoC ships, and its `ImuCalibration.source`
says so (file name and sha256).

| | `imu0/sensor.yaml` | Basalt `euroc_ds_calib.json` |
| --- | --- | --- |
| gyro noise density (rad/s/√Hz) | 1.6968e-4 | 2.82e-4 |
| accel noise density (m/s²/√Hz) | 2.0e-3 | 1.6e-2 |
| gyro bias random walk (rad/s²/√Hz) | 1.9393e-5 | 1e-4 |
| accel bias random walk (m/s³/√Hz) | 3.0e-3 | 1e-3 |
| static biases | none | gyro ≈ (-0.002, 0.020, 0.077) rad/s, accel ≈ (-0.003, 0.120, 0.067) m/s² |

- `sensor.yaml`: ETH's values for the VI-Sensor's ADIS16448 chip.
- Basalt: the Basalt authors' tuned estimator settings for EuRoC (the file RootSLAM ran EuRoC with), plus calibrated
  static biases (`calib_gyro_bias`, `calib_accel_bias`) that Basalt subtracts from every sample. The layer carries the
  four sigmas and the rate; the static biases have no place in `ImuCalibration` yet and are not carried.
- The A/B: slam-rs on all 11 sequences (GPU lane, `fast` profile, SE(3) ATE against the ground truth): Basalt's model is
  better on 10 of 11 (group means MH 11.95 → 7.75 cm, V2 14.88 → 10.47 cm), and with `sensor.yaml`'s V1_02_medium
  diverges (the estimate spans 11 km; a second draw gave the identical trajectory). slam-rs's `docs/reproduce.md`
  (EuRoC) has the per-sequence numbers.
- Untested hypothesis: the pipeline does not carry the static biases, so slam-rs starts at zero bias, and `sensor.yaml`'s
  tight gyro bias walk cannot absorb the 0.077 rad/s z offset, while Basalt's five times looser walk can.
- Follow-up: carry static biases (the deferred IMU intrinsics in the typed IMU metadata redesign) and run the A/B again
  with `sensor.yaml`'s noise plus the biases. `read_imu_sensor` (`datasets/asl_euroc.py`) still reads the file's values
  for that; no second layer is written.

## Timing

All 11 sequences in about 50 s wall with `--jobs 2` (97 s of per-sequence time, encode nearly all of it); gt and sensor_metadata alone rebuild in
under a second each, from the small files, without the frames.

## Known gaps

- The cameras are radtan (EuRoC's calibration); RootSLAM ran Basalt's double-sphere cameras.
- The static IMU biases above (follow-up).
- `pointcloud0`, the Vicon room scan, is not converted; a later static layer can add it.
