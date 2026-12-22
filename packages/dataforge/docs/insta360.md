# Insta360

![Insta360: SLAM map points and trajectories, and both fisheye lenses](media/datasets/insta360.webp)

*`insta360__VID_20261113_145021_00_003` at 42 s: the map points and trajectories of our own SLAM layer on this segment
(left); both fisheye lenses with the tracked features (right).*

## Source

- Local device captures from Insta360 dual-fisheye cameras (the X4 Air and the X5 have device profiles). There is
  no upstream release and no download: copy the camera's `.insv` clips into `--root`.
- Catalog name `dataforge.<tier>.insta360`. Each `.insv` clip directly in `--root` is one sequence, named by its file stem. A two-file
  clip (lens 0 in `…_00_…`, lens 1 in `…_10_…`) is one sequence, named by its `_00_` file.
- `--tier smoke|small|<N>gb` (`dataforge.tiers`) lists the clips in `--root` with their `.insv` bytes, grouped by
  capture day (`VID_<YYYYMMDD>_…`). The base is about 0.28 of the clip (X4 Air; 0.14 on the X5). Clips are never deleted.
- The base is the chunk stream of `insta360_io.InsvReader` (`packages/insta360-io`): the cameras, the exposure and the
  IMU as the reader gives them. dataforge re-encodes each lens to AV1 at most 1920 pixels wide
  (`dataforge/dual_fisheye_video.py`) and adds the exoego tags, the IMU noise model and the capture properties.
- What the file does not carry (IMU-to-rig rotation, lever arm, frame-time model, readout, IMU noise) comes from a
  measured device profile in insta360-io's `insta360_profiles.toml`. A clip without a profile converts, but its IMU
  gets no pose and no noise model, and slam-rs refuses the recording.
- `clock_source`: "Insta360 trailer clock; frames at the middle row's mid-exposure time", or "frames at the raw
  exposure-record stamps (no device profile)".
- Layers: `base` by default; `panorama` (`--panorama`), `cube` (`--cube`) and `cube_view` (`--cube-view`) on request.

## Raw inventory

The camera's SD card holds `DCIM/` and `MISC/`. The converter reads only the `.insv` clips. "Same clip" rows are
streams and trailer records inside one `.insv` file.

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `Camera*/VID_*.insv`: the two lens video tracks (H.264 or HEVC); two-file clips `VID_*_00_*.insv` + `VID_*_10_*.insv` | clip frame rate | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `/world/rig_00/cam_00/pinhole/video`, `cam_01/pinhole/video`; lens `k` is `cam_0k` whichever track holds it (`stream_id`); box-filtered to at most 1920 wide |
| ❌ | Same clip: any mp4 track besides the two lens video tracks | — | — | — | The reader opens only the lens video tracks |
| ⚠️ | Same clip, trailer record 1: factory lens strings `offset_v6`, `offset_v3` (with `window_crop`) | static | base | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_2d.svg" width="14" alt="2D"> `Pinhole` + `DistortionModel`, `DistortionCoefficients` (custom) | `cam_NN` `cam_from_rig` (`ChildFromParent`); `cam_NN/pinhole`: paraxial `Pinhole` at the stored size and the `mei_v6_unified` (else `mei_v3_unified`) coefficients; `offset_v1`, `offset_v2` not used |
| ✅ | Same clip, trailer record 1: `camera_type`, `firmware`, `resolution`, `frame_rate`, `rolling_shutter_ms` | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | Property `insta360` (camera type, firmware, source file, profile); `rolling_shutter_readout_s` and `camera_model` on `cam_NN`; camera source size on each camera; they select the device profile |
| ❌ | Same clip, trailer record 1: `gyro_timestamp_ms`, `stream_type`, `multi_track_order` | static | — | — | Not logged as values |
| ✅ | Same clip, trailer record 3: IMU (gyro, accel; raw-gyro scale from `acc_range_g`, `gyro_range_dps`) | about 1 kHz | base | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` | `/world/rig_00/imu_00/gyro` (rad/s), `imu_00/accel` (m/s²), in the IMU's axes |
| ✅ | Same clip, trailer records 4 and 12: per-frame exposure stamp and shutter time of lens 0 and lens 1 | per frame | base | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` · `SeriesLines` | `cam_NN/exposure` (s); record 4 stamps plus the profile's time model give every frame time |
| ❌ | Same clip, trailer record 2: thumbnail | static | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`EncodedImage`* | A preview; the lens videos carry the pictures |
| ❌ | Same clip: other trailer records | — | — | — | The reader locates records 1, 3, 4 and 12 only |
| ✅ | Device profile `insta360_profiles.toml` (insta360-io, not shipped), chosen by camera type, lens type, frame rate and readout | static | base, sensor_metadata | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `ImuCalibration` (custom) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `ImuTimeShift` (custom) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | Identity `imu_00` transform (the rig reference); `sensor_metadata`: placeholder IMU noise model and a zero `ImuTimeShift` on `imu_00`; rig node tags; `pano_from_imu` in the `insta360` property; absent without a profile |
| ✅ | Both lens tracks of `VID_*.insv`, joined | per frame | panorama | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | `/world/rig_00/pano`: RGB equirectangular panorama, twice the lens width, with its encoder and seam settings; `--panorama` only |
| ✅ | Both lens tracks of `VID_*.insv`, as six cube faces | per frame (`cube_stride`, default 1) | cube | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_2d.svg" width="14" alt="2D"> `Pinhole` · `VideoStream` (AV1) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | `/world/rig_00/cam_02 .. cam_07` (`cube6_front0` .. `cube6_down`), `pinhole/video`; `--cube` only |
| ✅ | Same six faces | per frame (`cube_view_stride`) | cube_view | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `cam_02 .. cam_07/pinhole/video_view`; `--cube-view` only |
| ❌ | `Camera*/LRV_*.lrv` | clip frame rate | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`VideoStream`* | Low-resolution preview of the same clip; the full-resolution lenses are logged |
| ❌ | `Camera*/VID_*.insv.pb`, `Camera*/LRV_*.lrv.pb` | static | — | — | Camera sidecars per clip; not read, the clip's trailer carries the metadata |
| ❌ | `MISC/VID_*.insv.thumb*` | static | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`EncodedImage`* | Thumbnails for the camera's gallery |
| ❌ | `DCIM/fileinfo_list.list`, `DCIM/.editinfo_list.list`, `MISC/RECRST_IDX*.SUCC` | static | — | — | Camera bookkeeping files; no capture data |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

**Archetype check:** every row uses a matching typed archetype. The static `AnyValues` on the camera, rig and
panorama nodes (`camera_model`, `rolling_shutter_readout_s`, names, encoder settings) are scalar tags, not structured
data. The lens model is typed through the simplecv `DistortionModel` and `DistortionCoefficients` components beside
the `Pinhole`.
