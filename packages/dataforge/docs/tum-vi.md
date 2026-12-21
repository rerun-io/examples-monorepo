# TUM-VI (tum-vi)

![TUM-VI: the rig path, the stereo fisheye pair and IMU plots](media/datasets/tum-vi.webp)

*`tum-vi__corridor1` at mid-sequence: the path (top left), the rig that follows it (bottom left), the stereo pair
(right), gyroscope and accelerometer (bottom).*

The TUM Visual-Inertial benchmark, 512×512 16-bit release, recorded with a hand-held rig. The converted tree holds 20
sequences: `room1-6`, `corridor1-5`, `magistrale1-6` and `slides1-3`. TUM also ships `outdoors1-8`; they are not in
the tree. Each has a hardware-synchronized fisheye stereo pair, a 200 Hz IMU and
motion-capture ground truth. dataforge converts the raw ASL tree directly (`datasets/asl_tumvi.py` and its readers in
`datasets/asl_tumvi_source.py`, over the shared `datasets/asl.py`, the path EuRoC also takes).

## Source

- TUM's per-sequence `dataset-<name>_512_16` release, in ETH ASL's `mav0/` format plus a `dso/` directory.
- Catalog name `dataforge.<tier>.tum-vi`. A sequence becomes the recording `tum-vi__<name>` (`room1`, `magistrale4`, ...).
- Capture properties: `sequence`, `num_frames`, `duration_s`, `unpaired_cam0`, `unpaired_cam1` and `clock_source`.

## Get the raw data

`download` fetches each selected sequence's tar from TUM's server (size and TUM's MD5 pinned in `asl_tumvi.TARS`; 1.1 GB for
`corridor4` to 20 GB for `outdoors6`, 16 ranged streams at ~100-150 MB/s; TUM caps one stream near 14 MB/s) and extracts only what convert reads:
`mav0/{cam0,cam1,imu0,mocap0}` and `dso/{camchain,imu_config}.yaml`, one `dataset-<name>_512_16/` directory per sequence.
`convert` reads the tree in place and deletes a sequence's directory and tar once its layers are written (`--keep-raw`
keeps them).

```bash
export DATAFORGE_OUTPUT_ROOT=<rrd tree>
pixi run -e dataforge --frozen dataforge-download tum-vi --root <dir> --sequences corridor4   # every sequence: drop --sequences
pixi run -e dataforge --frozen dataforge-convert --jobs 2 tum-vi --root <dir>
pixi run -e dataforge --frozen dataforge-register tum-vi --root <dir>
```

## Raw inventory

Paths are per sequence, under `dataset-<name>_512_16/`. All 20 sequences ship the same file set.

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ⚠️ | `mav0/cam{0,1}/data.csv` and `cam{0,1}/data/<ns>.png`: 512×512 16-bit grey, about 12 significant bits; `dso/cam{0,1}/images` links to the same PNGs | 20 Hz | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `/world/rig_00/cam_{00,01}/pinhole/video` on the csv stamps. The 8-bit video keeps the top 8 bits. Only the frames both cameras took at one stamp are logged; the rest (magistrale4: its last cam0 frame) are counted in `property:capture:unpaired_cam{0,1}` |
| ✅ | `dso/camchain.yaml`: Kalibr equidistant (KB4) intrinsics, `T_cam_imu`, resolution per camera | static | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `PinholeWithDistortion` (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | `/world/rig_00/cam_{00,01}`: `camera_model` `kb4`; `rig_T_cam` = `T_cam_imu` inverted; node tags `name`, `kind`, `camera_model`. The stereo extrinsic `T_cn_cnm1` is a copy and is not read |
| ❌ | `dso/cam{0,1}/camera.txt`: DSO's normalized EquiDistant intrinsics and crop | static | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`PinholeWithDistortion`* (custom) | A copy of `camchain.yaml` in DSO's format |
| ❌ | `dso/cam{0,1}/pcalib.txt`: DSO's 256-entry photometric response | static | — | — | Photometric calibration; the video is not corrected, and no archetype fits a response curve |
| ❌ | `dso/cam{0,1}/vignette.png`: 512×512 16-bit vignette | static | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`Image`* | Photometric calibration; not applied |
| ❌ | `dso/cam{0,1}/times.txt`: frame stamps and exposure times (1.0 to 4.7 ms on room1) | 20 Hz | — | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> *`Scalars`* | The exposure times are not logged; the stamps repeat `data.csv` |
| ✅ | `mav0/imu0/data.csv`: gyro (rad/s) and accel (m/s²) | 200 Hz | base | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | `/world/rig_00/imu_00/gyro` and `/accel`; identity `rig_T_imu` and node tags on `/world/rig_00/imu_00` (the rig frame is the IMU frame) |
| ❌ | `dso/imu.txt`: the `imu0` samples plus one interpolated sample at each frame stamp (room1: 28,122 + 2,821 rows) | 200 Hz and 20 Hz | — | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> *`Scalars`* | DSO's copy; `imu0/data.csv` is logged |
| ✅ | `dso/imu_config.yaml`: Kalibr's inflated noise model (white noise ×2, bias random walk ×10 over the Allan values) and `update_rate` | static | sensor_metadata | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `ImuCalibration` (custom) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `ImuTimeShift` (custom) | `/world/rig_00/imu_00`: four sigmas and the rate, `source` names the file; a zero `ImuTimeShift`. The Allan values are comments in the file |
| ✅ | `mav0/mocap0/data.csv`: world_T_imu0 from the motion-capture room, quaternion w first | 120 Hz, in the room only | gt | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `LineStrips3D` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `ViewCoordinates` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | Every pose on `/world/rig_00`; the path at `/world/runs/gt/trajectory` and its trail at `/world/runs/gt/trail`, a row per stereo pair; `+z` up on `/`; `property:gt:span_*` lists the spans between gaps over 1 s |
| ❌ | `dso/gt_imu.csv` | 120 Hz, in the room only | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* | The same rows as `mocap0/data.csv` (byte-identical on room1) |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

**Archetype check:** every row uses a matching typed archetype. The `AnyValues` are node tags and properties.

## Clocks

Every stream keeps the dataset's own nanosecond stamps on `video_time`, unshifted. `frame_index` is the stereo pair
number. The camera and IMU stamps share one clock (`applied_time_shift_ns` 0). Outside the
motion-capture room there is no ground truth, so the corridor, magistrale and slides runs have ground truth at their
start and end only. In-room occlusions also split the spans: room1 has 2, room2 6, room3 5.

## Layers and entities

Recording id `tum-vi__<name>`, one rig `rig_00` whose reference is `imu_00`:

- `base`: `cam_00`, `cam_01` (AV1 video, KB4 pinhole), `imu_00` (gyro, accel), the capture properties.
- `gt`: world_T_imu0 on `rig_00`, the path, a trail a row per stereo pair, the `+z` world up, `property:gt:*` spans.
- `sensor_metadata`: `ImuCalibration` on `imu_00`, from `dso/imu_config.yaml`.
