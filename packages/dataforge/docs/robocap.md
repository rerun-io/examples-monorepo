# RoboCap (robocap)

![RoboCap: a SLAM trajectory and four of the six fisheye views](media/datasets/robocap.webp)

*`robocap__f408193e6447b3b0__s00000008` at mid-sequence: the trajectory of our own SLAM layer on this segment (left);
four of the six fisheye cameras (right).*

Our own head-worn capture rig: six fisheye cameras and three IMUs on one cap. dataforge converts each
`(device, session)` into one `base` recording (`datasets/robocap.py`). The factory Kalibr calibration supplies the
cameras and the IMU noise model (`dataforge/robocap_kalibr.py`). The captures are private.

## Source

- The corpus is our own recordings, copied from the caps. There is no upstream release.
- Catalog name `dataforge.<tier>.robocap`. Recording id `robocap__<serial>__s<session, 8 digits>`.
- One recording is one session. The recorder rolls every stream to new files every ~10 minutes (a segment).
  `convert` merges all segments of a session on the shared device clock. It remuxes the video; it does not re-encode.
- The converter accepts only caps that `CAPS` lists by serial (Cap A, Cap B). Each cap has its own factory calibration
  folder, `0factory-calibration-<serial>/`. A serial without a calibration folder stops the conversion.
- The rig node `/world/rig_00` carries `cap_name`, `cap_serial`, `calibration_source` and `calibration_date` from
  `CAPS`. The rig reference is `imu_00` (the dev0 IMU): every Kalibr extrinsic is an IMU-from-camera transform.

## Get the raw data

- `dataforge-download robocap` only verifies the local corpus: it needs `*_session_*` and `0factory-calibration-*`
  folders under the root. There is no remote fetch.
- Default root: `RobocapConfig.root` (`/mnt/nas/ssd-8tb/datasets/dataforge-raw/robocap`); override with `--root`. The
  cap mesh defaults to `<root>/robocap-mesh/3DModel.glb` (`--mesh-path`).
- `--tier smoke|small|<N>gb` (`dataforge.tiers`) lists the sessions on the root with their folder bytes, grouped by cap
  serial; the final output is about the raw size (`final_per_raw` 1.0, measured on 7 sessions). Nothing is deleted.

## Raw inventory

Paths are relative to the corpus root. `<serial>` is the cap serial, `<S>` the session, `<G>` the segment, `<D>` the
device index in a file name. Only `<serial>_session_<S>` folders convert: copies with a suffix (`-old`,
`-recorded-<date>`) do not match. The cameras are, in rig order, `left-front`, `right-front`, `left-eye`, `right-eye`,
`left`, `right` (`cam_00` to `cam_05`).

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `<serial>_session_<S>/video_dev<D>_session<S>_segment<G>_{left-front,right-front,left-eye,right-eye,left,right}.mp4`, H.264 | 30 Hz | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` | `/world/rig_00/cam_00..05/pinhole/video`, remuxed, not re-encoded; every segment of the session in one stream; times = container `comment` tag (capture start on the device clock, µs) + sample PTS; a file without the tag leaves a gap in its camera |
| ✅ | `<serial>_session_<S>/IMUWriter_dev0_session<S>_segment<G>.db`: tables `gyro_data`, `acc_data` | ~200 Hz | base | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `/world/rig_00/imu_00/gyro` (rad/s) and `/accel` (m/s²): raw counts times the Basalt scale factors; stamps minus the cap's mean factory camera-to-IMU shift; identity `rig_T_imu` on `imu_00`; a malformed db is skipped |
| ❌ | `<serial>_session_<S>/IMUWriter_dev{1,2}_session<S>_segment<G>.db` | ~200 Hz | — | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> *`Scalars`* | Only the middle IMU (dev0) is logged; dev1 and dev2 are a TODO |
| ❌ | `<serial>_session_<S>/MAGWriter_dev3_session<S>_segment<G>.db` | ~110 Hz | — | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> *`Scalars`* | The converter does not read the magnetometer |
| ✅ | `0factory-calibration-<serial>/imus_cam_<pair>_extrinsic/imus_cam_<pair>_extrinsic-camchain-imucam.yaml`: `intrinsics`, `distortion_coeffs`, `resolution`, `T_cam_imu`; `<pair>` = `lr_front`, `lr_eye`, `l`, `r` | static | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `PinholeWithDistortion` (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | `/world/rig_00/cam_NN`: Kannala-Brandt k1-k4 pinhole, OpenCV RDF; `rig_T_cam` from `T_cam_imu`; node `name`, `kind` `grayscale` |
| ✅ | Same file: `timeshift_cam_imu` | static | sensor_metadata | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `CameraImuTimeOffset` (custom) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `ImuTimeShift` (custom) | Each camera's shift as `CameraImuTimeOffset` on `cam_NN`; the mean of `left_front`, `right_front`, `left`, `right` is subtracted from the IMU stamps and stated on `imu_00` as `ImuTimeShift` (applied shift, source, spread) |
| ✅ | `0factory-calibration-<serial>/imus_intrinsic/imu_mid_0.yaml` | static | sensor_metadata | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `ImuCalibration` (custom) | `/world/rig_00/imu_00`: gyro and accel noise densities, bias random walks, update rate, source file |
| ❌ | `0factory-calibration-<serial>/imus_intrinsic/imu_{right_1,left_2}.yaml` | static | — | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> *`ImuCalibration`* (custom) | Noise models of dev1 and dev2, which are not logged |
| ❌ | `0factory-calibration-<serial>/imus_cam_<pair>_extrinsic/imus_cam_<pair>_extrinsic-imu.yaml` | static | — | — | Kalibr's IMU input for each camera-IMU run; the noise model comes from `imus_intrinsic/imu_mid_0.yaml` |
| ❌ | `0factory-calibration-<serial>/imus_cam_<pair>_extrinsic/cam_<pair>_intrinsic-camchain.yaml` | static | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`PinholeWithDistortion`* (custom) | Camera-only Kalibr result; the camera-IMU file repeats these intrinsics with the extrinsic |
| ❌ | `0factory-calibration-<serial>/imus_cam_<pair>_extrinsic/imus_cam_<pair>_extrinsic-results-imucam.txt`, `cam_<pair>_intrinsic-results-cam.txt` | static | — | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> *`TextDocument`* | Kalibr result summaries for people; the YAML files hold the values |
| ❌ | `0factory-calibration-<serial>/imus_cam_<pair>_extrinsic/imus_cam_<pair>_extrinsic-report-imucam.pdf`, `cam_<pair>_intrinsic-report-cam.pdf` | static | — | — | Kalibr PDF reports for people |
| ❌ | `0factory-calibration-<serial>/robocap-basalt-calib.json`, `robocap-basalt-calib-stereo.json` (Cap A only) | static | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`PinholeWithDistortion`* (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* | Basalt conversions of the same factory calibration; the converter reads the Kalibr files |
| ✅ | `robocap-mesh/3DModel.glb` | static | base | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Asset3D` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `/world/rig_00/mesh`: the photogrammetry scan of the cap with a hand-tuned rig alignment; skipped when unreadable |
| ❌ | `robocap-mesh/3DModel.{obj,mtl}`, `3DModel/baked_mesh_<id>_{tex0,norm0,ao0}.png` | static | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Asset3D`* | Source files of the same scan; the GLB is used |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

**Archetype check:** every row uses a matching typed archetype. The camera-to-IMU time shifts are typed
`CameraImuTimeOffset` and `ImuTimeShift` in the `sensor_metadata` layer.

## Clocks

Both sensors use boot-relative device timestamps, not Unix time. `video_time` is the raw camera clock, a duration
timeline. Each video sample is at `comment_us * 1000 + pts_ns`. IMU samples are at `t_imu_ns - shift`; `shift` is the
mean factory `timeshift_cam_imu` of the four cameras slam-rs feeds. Segments of one boot share the axis, so a merged
session needs no retiming. The capture properties state `start_time_ns`, `num_segments`, `num_timed_segments` and
`segment_starts_ns`.

## Layers and entities

`base` only: one rig `rig_00`, six cameras `cam_00..05`, `imu_00` (dev0), the cap mesh. No `ViewCoordinates` at `/`:
a pose layer owns the world frame. The blueprint lays out a `basalt` pose run and the slam-rs runs, which other layers
write.
