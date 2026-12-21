# EuRoC MAV (euroc)

![EuRoC MAV: trajectory, stereo pair and IMU plots](media/datasets/euroc.webp)

*`euroc__MH_01_easy` at mid-sequence: the ground-truth path (top left), the rig that follows it (bottom left), the
stereo pair (right), gyroscope and accelerometer (bottom).*

ETH ASL's micro aerial vehicle benchmark: 11 sequences flown in a machine hall (MH_01-05) and a Vicon room (V1_01-03,
V2_01-03), each a hardware-synchronized stereo pair, a 200 Hz IMU and ground truth. dataforge converts the raw ASL tree
directly (`datasets/asl_euroc.py` over the shared `datasets/asl.py`, the path TUM-VI also takes); VSLAM-LAB's copy is not
used, because its `rgb.csv` pairs the two cameras by row count.

## Source

The ETH research collection serves one zip per room: `machine_hall.zip` (12.7 GB), `vicon_room1.zip` (6.0 GB) and
`vicon_room2.zip` (6.0 GB). Each holds a ROS bag and an ASL zip (`<sequence>.zip`) per sequence; only the ASL zip is read.

## Get the raw data

```bash
export DATAFORGE_RAW_ROOT=<raw tree>       # download lands euroc/<room>.zip and euroc/<sequence>/mav0/ there
export DATAFORGE_OUTPUT_ROOT=<rrd tree>
pixi run -e dataforge --frozen dataforge-download euroc --sequences V1_02_medium   # or every sequence: drop --sequences
pixi run -e dataforge --frozen dataforge-convert --jobs 2 euroc                      # or: euroc --sequences V2_03_difficult MH_04_difficult
pixi run -e dataforge --frozen dataforge-register --catalog-url <catalog> euroc
```

`download` fetches the room archives that hold the selected sequences (size and the MD5 the collection lists are pinned
in `asl_euroc.ROOMS`; 4 ranged streams of 256 MiB, as the collection allows, ~35 MB/s; an interrupted archive restarts) and extracts from each sequence's ASL zip only what convert reads:
`cam0`, `cam1`, `imu0` and `state_groundtruth_estimate0`. `convert` deletes a sequence's files once its layers are
written, and a room archive after the last selected sequence it holds (`--keep-raw` keeps them).

Put both trees on fast storage: the conversion reads every PNG once (6-14 s a sequence on an RTX 5090, encode bound).

## Raw inventory

Paths are per sequence, under `<sequence>/mav0/`. The machine hall (MH) ships `leica0`; the Vicon room (V1, V2) ships
`vicon0` and `pointcloud0`.

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ⚠️ | `mav0/cam{0,1}/data.csv` and `cam{0,1}/data/<ns>.png`: 752×480 8-bit grey | 20 Hz | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `/world/rig_00/cam_{00,01}/pinhole/video` on the csv stamps. Only the frames both cameras took at one stamp are logged; the rest are counted in `property:capture:unpaired_cam{0,1}` (notes below) |
| ✅ | `cam{0,1}/sensor.yaml`: pinhole intrinsics, radial-tangential k1 k2 p1 p2, resolution, `T_BS` = body_T_cam | static | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `PinholeWithDistortion` (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | `/world/rig_00/cam_{00,01}`: basalt's `pinhole-radtan8` with a zero tail and no validity radius; `rig_T_cam` = `T_BS`; node tags `name`, `kind`, `camera_model` |
| ✅ | `imu0/data.csv`: gyro (rad/s) and accel (m/s²), ADIS16448 | 200 Hz | base | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | `/world/rig_00/imu_00/gyro` and `/accel`; identity `rig_T_imu` and node tags on `/world/rig_00/imu_00` |
| ⚠️ | `imu0/sensor.yaml`: `T_BS`, noise densities, random walks, rate | static | base | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `T_BS` must be the identity, else the converter refuses the sequence; so the identity `rig_T_imu` on `imu_00` holds. The noise values are not logged (they would be *`ImuCalibration`*): the next row replaces them |
| ✅ | Not shipped: Basalt's EuRoC noise model, `euroc_ds_calib.json`, as constants in the converter | static | sensor_metadata | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `ImuCalibration` (custom) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `ImuTimeShift` (custom) | `/world/rig_00/imu_00`: four sigmas and the rate, `source` names the file and its sha256; a zero `ImuTimeShift`. Its static biases are not carried ("Why Basalt's IMU noise") |
| ⚠️ | `state_groundtruth_estimate0/data.csv`: world_T_imu0, quaternion w first; ASL's batch fit of the tracker poses and the IMU | 200 Hz | gt | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `LineStrips3D` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `ViewCoordinates` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | Every pose on `/world/rig_00`; the path at `/world/runs/gt/trajectory` and its trail at `/world/runs/gt/trail`, a row per stereo pair; `+z` up on `/`; `property:gt:*` spans. The velocity `v_RS_R` and the IMU bias columns `b_w_RS_S`, `b_a_RS_S` are not logged: they would be *`Scalars`* |
| ❌ | `state_groundtruth_estimate0/sensor.yaml`: how the estimate was made, `T_BS` identity | static | — | — | Not read; the gt layer's `source` property names the estimate |
| ❌ | `leica0/data.csv` (MH): Leica Nova MS50 prism positions | about 20 Hz | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Points3D`* | The raw tracker measurements the ground truth is fitted to |
| ❌ | `leica0/sensor.yaml` (MH): the prism's `T_BS` | static | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* | Belongs to `leica0/data.csv`, which is not logged |
| ❌ | `vicon0/data.csv` (V1, V2): Vicon marker-body poses | 100 Hz | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* | The raw tracker measurements the ground truth is fitted to |
| ❌ | `vicon0/sensor.yaml` (V1, V2): the marker body's `T_BS` | static | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* | Belongs to `vicon0/data.csv`, which is not logged |
| ❌ | `pointcloud0/data.ply` (V1, V2): Leica MS50 laser scan of the Vicon room from 6 positions, about 110 MB | static | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Points3D`* | A static map; a later layer can add it |
| ❌ | `pointcloud0/sensor.yaml` (V1, V2): the scan's `T_WR` | static | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* | Belongs to the scan, which is not logged |
| ❌ | `mav0/body.yaml`: a comment that names the MAV (AscTec Firefly) | static | — | — | No data |
| ❌ | `<room>.zip` (machine hall, Vicon room 1 or 2) and the `<sequence>.zip` (ASL) inside it per sequence | static | — | — | The archives `download` fetches; it extracts the rows above from `<sequence>.zip`, and `convert` deletes both once their sequences are converted |
| ❌ | `<sequence>.bag`: a ROS bag beside each `<sequence>.zip` | — | — | — | The same streams as the ASL tree; never extracted |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

**Archetype check:** every row uses a matching typed archetype. The `AnyValues` are node tags and properties.

Stereo pairs: the cameras share stamps, but not every frame exists in both. MH_04_difficult drops 1 cam0 frame (2032
pairs), V1_02_medium 1 cam1 frame (1710), V2_03_difficult 1 cam0 and 415 cam1 frames (1921: cam0 runs at 10 Hz in
stretches from 21.4 s on); the other eight have the same stamps in both. Only frames both cameras took at the same stamp
are converted; the rest are counted in `property:capture:unpaired_cam0` / `unpaired_cam1`.

The extracted zips also hold macOS residue (`.DS_Store`, `__MACOSX/`); it is not data.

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
