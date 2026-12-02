# HOT3D Aria and Quest 3

![HOT3D: hand and object meshes around the Aria frustums, and the RGB and SLAM views](media/datasets/hot3d.webp)

*`hot3d-aria__P0001_4bf4e21a` at mid-sequence: the hand meshes, the object meshes and the Aria frustums, following the
headset (left); the RGB and both SLAM cameras with the projected hands (right).*

## Source

HOT3D CDN release `v4.0.0`: <https://www.projectaria.com/datasets/hot3D/>.

Catalog names are `dataforge-hot3d-aria` and `dataforge-hot3d-quest3`; recording identities are
`hot3d-<device>__<sequence>`. Samples are registered by the driver as
`hot3d-aria-sample` and `hot3d-quest3-sample`.
`property:capture:source_resolution` preserves each native stream's resolution,
and `source_revision` records the release (`HOT3D v4.0.0`; the URL files' sha1sums
pin its files, and they did not change between the 2026-09-24 and 2026-09-26 lists). Episode properties include participant, native object IDs
and `has_gt`. Table cards decode only the primary camera.

Aria has three ~30 Hz cameras (1408×1408 RGB and two 640×480 gray SLAM streams),
and two IMUs at about 1000 and 800 Hz. Quest has two 1280×1024 gray cameras at
30 Hz and no IMU. Images from both devices rotate 90° clockwise for display.
The Quest decision was checked on a decoded native left-camera frame from
`P0002_5a9cfa51`: the unrotated table and monitor are sideways. This source-frame
check was confirmed in the viewer: in the sample screenshots (below) the rotated Quest panes are upright.
Output sizes are 1408×1408 / 480×640 for Aria and 1024×1280 for Quest.

Both devices use **`camera_models.json`**, the calibration solved with the GT.
Aria's JSON differs from its VRS factory calibration and from simplecv's MPS
online calibration. Aria has 15 parameters with a single focal length; Quest
has 16 with separate fx/fy fields, which must be equal (otherwise conversion
raises with both values). Both layouts go through simplecv's `Fisheye624Parameters` and
`fisheye624.rotate_cw90` (projectaria-tools' `rotate_camera_calib_cw90deg`, repeated), including
`max_solid_angle`. Rotation updates dimensions, principal point, distortion and
camera basis together. Each camera stream retains the rotated full FISHEYE624
calibration for the derived projections layer. The
`Fisheye62Parameters` path drops the four thin-prism terms from FISHEYE624;
the logged pinhole is an approximation, and the videos retain their fisheye
appearance. The projections layer uses the full lens model; video is not undistorted.

Aria world coordinates are right-handed Z-up; Quest follows the headset's
right-handed Y-up world. The moving rig is the GT device frame, not a camera
or IMU origin. Aria IMU extrinsics come from VRS factory calibration, bridged
into the GT device frame through the common physical SLAM-left camera:
`gt_device_T_factory_device = gt_device_T_left @ inverse(factory_device_T_left)`.
Raw gyro/accel values are retained without rectification.

## Get the raw data

### Access

Manual, about 5 minutes; the links last about three weeks.

1. Open <https://www.projectaria.com/datasets/hot3D/>, sign in with a Meta account and accept the terms.
2. Download `Hot3DAria_download_urls.json`, `Hot3DQuest_download_urls.json` and `Hot3DAssets_download_urls.json`.
3. Keep the three files outside the repository (for example `~/Downloads`, mode 600); they are secrets.
4. Check: `pixi run -e dataforge dataforge-download --list-remote hot3d-aria --url-file <Aria URL file>` lists sequences.
5. Renew when `download` reports an expired link: repeat steps 1-2.


The release is fetched from Meta's CDN with the signed URL files you
download (after accepting the licence) from
<https://www.projectaria.com/datasets/hot3D/>: `Hot3DAria_download_urls*.json`,
`Hot3DQuest_download_urls*.json` and `Hot3DAssets_download_urls*.json`. The links
expire about three weeks after issue; `download()` stops with that message before
any request when a link has expired. The URL files are secrets: keep them out of
the repo and out of logs. dataforge never prints, logs or writes a URL.

```bash
U=~/Downloads   # where the three URL files are
# list what the CDN offers (JSON lines: key, size_bytes, files)
pixi run -e dataforge dataforge-download --list-remote hot3d-aria --url-file $U/Hot3DAria_download_urls.json
# fetch two sequences plus the shared object GLBs
pixi run -e dataforge dataforge-download hot3d-quest3 --url-file $U/Hot3DQuest_download_urls.json \
    --assets-url-file $U/Hot3DAssets_download_urls.json --sequences P0003_cae067da P0002_1464cbdc
# fetch everything (drop --sequences)
pixi run -e dataforge dataforge-download hot3d-aria --url-file $U/Hot3DAria_download_urls.json \
    --assets-url-file $U/Hot3DAssets_download_urls.json
```

Per sequence, `download()` fetches only what the converter reads: `main_vrs`
(saved as `recording.vrs`), `ground_truth.zip` and `hand_data.zip`. It extracts
the members the converter reads (not `box2d_*.csv` or `license.txt`) and then
removes the zip. The preview mp4 and every MPS archive are skipped. Once, for both
devices, it fetches `assets.zip` and extracts the 33 GLBs, then `instance.json`
last, so `instance.json` marks a finished extraction. A lock on `assets/.lock`
serialises that step, so `hot3d-aria` and `hot3d-quest3` downloads can run at the
same time. The assets URL file is needed only until `instance.json` is there.
The URL file must be the device's own (`dataset_name` is checked before any fetch).

130 sequences (62 Aria, 68 Quest 3) are HOT3D's test split: `metadata.json` says
`have_hand_object_pose_gt: false`, `ground_truth.zip` has no `masks/`, and
`hand_data.zip` holds only empty files. `download()` extracts what the zip has and
skips `hand_data.zip` for these sequences; they convert to the base layer only.

| | sequences | fetched | all files listed | saved |
|---|---|---|---|---|
| Aria | 198 | 331.0 GB | 526.4 GB | 195.4 GB (MPS 177.5, preview 17.8) |
| Quest 3 | 226 | 386.6 GB | 393.8 GB | 7.2 GB (preview) |
| assets (shared) | | 0.16 GB | | |

Every file lands as `<name>.part` first, is resumed on a rerun (HTTP Range), and
is renamed into place only when its size and the URL file's sha1 match. A
corrupt `.part` is removed, so the next run fetches it again. Extracted members
are written atomically. A rerun skips a VRS already at its listed size and a zip
whose required members are all present (the rule discovery uses, below). A zip
left in place by an interrupted extraction was verified before its rename and is
extracted again without a new fetch. `download()` then writes
`Hot3D{Aria,Quest}_manifest.json` (names, sizes, sha1sums; no URLs) into the
root. Discovery and `--list-remote` read it without the URL file. Measured
2026-09-26: one stream at 53–65 MB/s including sha1 and extraction.

A complete sequence needs `recording.vrs` at the listed size and every extracted
member. Discovery lists only complete sequences and prints why it skips a partial
one. It does not need other sequences, so a batch run can delete a converted
sequence's `RemoteSequence.files`. For a test-split sequence those `files` name
annotation members it never got, so delete them with `missing_ok`; `size_bytes`
also counts its unfetched ~1.4 kB `hand_data.zip`. Discovery skips a folder that
holds no file (a pruned sequence) silently. Register needs only the rrds; the blueprints read
no raw file. Truncated or invalid sequence metadata skips that sequence; a
malformed manifest remains fatal. No-GT metadata selects base only and requires
VRS, metadata and camera calibration, without annotation files.

The default root is `paths.raw_root() / "hot3d"`. Set `DATAFORGE_RAW_ROOT` to the
**parent** of `hot3d`, or set the dataset's `root` directly. The converter refuses
an output or temporary-work root beneath the raw root.

## Raw inventory

Per sequence the CDN ships `<seq>_main_recording.vrs`, `<seq>_ground_truth.zip`, `<seq>_hand_data.zip` and
`<seq>_preview_rgb.mp4`. Each Aria sequence also ships six MPS zips. `Hot3DAssets_assets_assets.zip` holds the shared
objects. Paths below are the members after extraction; the zip that holds them follows in the row.

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `<seq>/Hot3D{Aria,Quest}_v4.0.0_<seq>_main_recording.vrs`, saved as `<seq>/recording.vrs`: Aria stream `214-1` RGB, 1408×1408 | ~30 Hz, device clock | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `/world/rig_00/cam_00/pinhole/video`, turned 90° clockwise |
| ✅ | Same VRS: Aria SLAM streams `1201-1`, `1201-2`, 640×480 gray | ~30 Hz, independent stamps | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `cam_01`, `cam_02` `pinhole/video`, turned 90° clockwise |
| ✅ | Same VRS: Quest streams `1201-1`, `1201-2`, 1280×1024 gray | 30 Hz, device grid | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `cam_00`, `cam_01` `pinhole/video`, turned 90° clockwise |
| ✅ | Same VRS: Aria IMU streams `1202-1`, `1202-2` | ~1000 / 800 Hz, device clock | base | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `/world/rig_00/imu_00`, `imu_01`: `/gyro` rad/s and `/accel` m/s², not rectified; static `rig_T_imu` |
| ❌ | Same VRS: Aria time streams `285-*`, inactive `286-1` | UTC / timecode | — | — | The shipped timecode mapping supplies the clock join |
| ⚠️ | Same VRS: factory calibration | static | base | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | Aria IMU extrinsics only, bridged into the GT device frame through the SLAM-left camera; camera geometry comes from `camera_models.json` |
| ⚠️ | `ground_truth.zip: <seq>/camera_models.json` | static | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `PinholeWithDistortion` (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | `/world/rig_00/cam_<i>`: `rig_T_cam`, rotated pinhole with FISHEYE62 distortion; node `name`, `kind`, `camera_model`, source size. The four thin-prism terms are dropped; the projections layer uses the full FISHEYE624 |
| ✅ | `ground_truth.zip: <seq>/headset_trajectory.csv` | every native label stamp | base | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `/world/rig_00`, world-from-device in metres; only when the sequence has GT |
| ✅ | `ground_truth.zip: <seq>/metadata.json` | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `property:episode:{participant_id,object_ids,has_gt}`; `has_gt` false selects the base layer only |
| ❌ | `ground_truth.zip: <seq>/timecode_devicetime_mapping.csv` (Aria) | every label stamp | — | — | Read, not logged: it joins each label timecode to device time exactly; no join by row count or nearest index |
| ✅ | `hand_data.zip: <seq>/umetrack_hand_pose_trajectory.jsonl` | all native rows, usually three per Aria frameset | hand_pose | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Points3DWithConfidence` (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | `/world/gt/coco133_xyz` (UmeTrack FK landmarks); `/world/gt/hands/<side>/wrist`, `/confidence`, `/joint_angles` (22 angles) |
| ✅ | `umetrack_hand_pose_trajectory.jsonl` + `umetrack_hand_user_profile.json` | same census | hand_mesh | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Mesh3D` | `/world/gt/hands/<side>/mesh`, skinned for rows with finite angles and a positive score; other rows empty |
| ✅ | `umetrack_hand_pose_trajectory.jsonl` + `camera_models.json` + `headset_trajectory.csv` | same census | projections | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `Points2DWithConfidence` (custom) · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `<pinhole>/coco133_uv_projected` on every camera, full FISHEYE624; `property:projections:{derived_from,camera_model}` |
| ✅ | `hand_data.zip: <seq>/umetrack_hand_user_profile.json` | static | hand_pose | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `TextDocument` | `/world/gt/hands/profile`, verbatim JSON; the typed model drives FK and skinning |
| ✅ | `hand_data.zip: <seq>/mano_hand_pose_trajectory.jsonl` | its own stamps, joined on the label census | hand_pose | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | `/world/gt/hands/<side>/mano`: 15 PCA coefficients, 10 betas, wrist translation, wxyz quaternion; not drawn |
| ✅ | `ground_truth.zip: masks/mask_{good_exposure,hand_pose_available,hand_visible,headset_pose_available,object_pose_available,object_visible,qa_pass}.csv` | per stream, native label stamps | hand_pose | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | `/world/gt/quality/rig_00/cam_<i>/<name>`, 0/1 scalar; static `stream_id`. Quality does not rewrite source confidence |
| ✅ | `ground_truth.zip: <seq>/dynamic_objects.csv` | native label stamps, sparse per UID | object_pose | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` | `/world/gt/objects/<uid>` in metres, NaN in census gaps; `/confidence` 1 when posed |
| ✅ | `assets/instance.json` | static | object_pose | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | `/world/gt/objects/<uid>`: native `instance_id` and `name`; BOP IDs are not used |
| ✅ | `Hot3DAssets_assets_assets.zip: assets/*.glb`, 33 objects | static geometry, temporal visibility | object_mesh | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Asset3D` (GLB) · <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` | `/world/gt/objects/<uid>/mesh` in native object coordinates, texture transform stripped; hidden when unposed |
| ❌ | `ground_truth.zip: <seq>/box2d_hands.csv`, `box2d_objects.csv` | per-camera labels | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`Boxes2D`* | 2D boxes deferred; download does not extract them |
| ❌ | `<seq>_mps_slam_trajectories.zip: slam/closed_loop_trajectory.csv`, `slam/open_loop_trajectory.csv` | up to 1 kHz | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* | Dense MPS trajectories deferred; the GT headset trajectory owns the rig pose |
| ❌ | `<seq>_mps_slam_calibration.zip: slam/online_calibration.jsonl` | per frame | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`Pinhole`* | `camera_models.json` owns calibration |
| ❌ | `<seq>_mps_slam_points.zip: slam/semidense_points.csv.gz`, `slam/semidense_observations.csv.gz` | static map, per-frame observations | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Points3D`* | Semi-dense reconstruction deferred |
| ❌ | `<seq>_mps_eye_gaze.zip: eye_gaze/general_eye_gaze.csv`, `eye_gaze/personalized_eye_gaze.csv` | per eye-camera frame | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Arrows3D`* | Gaze deferred |
| ❌ | `<seq>_mps_slam_summary.zip: slam/summary.json`, also `eye_gaze/summary.json` | static | — | — | MPS diagnostics |
| ❌ | `mps/Hot3DAria_v4.0.0_<seq>_mps_artifacts.zip`: the same `slam/` and `eye_gaze/` files, empty `hand_tracking/` | — | — | — | Copies of the MPS rows above; the shipped benchmark hands are the hand source |
| ❌ | `<seq>/Hot3D{Aria,Quest}_v4.0.0_<seq>_preview_rgb.mp4` | ~30 Hz, derived preview | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`VideoStream`* | Not read or downloaded: the VRS is the image source |
| ❌ | `Hot3D{Aria,Quest,Assets}_download_urls*.json` | release metadata | — | — | Download only: names, sizes and sha1sums go, without URLs, into `Hot3D{Aria,Quest}_manifest.json`; URLs are never logged or written |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

The 130 test-split sequences (62 Aria, 68 Quest 3) ship `metadata.json` with `have_hand_object_pose_gt: false`, no
`masks/` and an empty `hand_data.zip`; they convert to the base layer only, without the headset trajectory. HOT3D
v4.0.0 ships no segmentation masks; the CSV quality masks above are the only masks. Not shipped, so not in the table:
prior `_simplecv/` outputs (never read or written) and download state (`*.part`, `.download/*.done`), which discovery
ignores.

**Archetype check:** the UmeTrack joint angles (`/world/gt/hands/<side>/joint_angles`) and the MANO parameters
(`mano_hand_pose_trajectory.jsonl`) are untyped `AnyValues`. They need a typed archetype with named fields. Every other
row uses a matching typed archetype.

## Clocks

`video_time` uses unshifted device nanoseconds. Each camera keeps its own native
capture stamps. Aria labels join `timestamp_ns` to `timecode_ns` exactly, row by
row, then use the shipped `devicetime_ns`. These are usually **1 ns before** the
VRS capture stamp; that difference is preserved. The offset changes during the
capture, so a constant time shift is incorrect. Quest capture timestamps are a
30 Hz grid as shipped, with no rebasing. `property:capture:clock_source` states
these conventions. `frame_index` is the secondary timeline: native camera index
for video, nearest primary frameset index for annotations only. This index does
not resample or alter their true timestamps. Ties go to the earlier primary
frame. The scene computes this index once and all annotation writers reuse it. IMU retains its native time axis;
no artificial camera frame index is assigned to IMU samples.

The label census is fixed before any annotation is read: Aria with GT uses
all mapping device stamps; Quest and every no-GT sequence use an identity
mapping over the full primary camera clock. Preview mode then cuts the census
at its stop stamp. Every nonzero label stamp must belong to that census,
including labels beyond a preview cutoff. Off-grid labels raise with the stamp;
rows with no camera frame to join, before the first or after the last census stamp or inside a gap where
the cameras dropped frames (longer than 1.5 census steps), are dropped and counted in stdout (three Quest 3
sequences ship one hand and object row after the last camera frame or at a frame both cameras dropped);
readers never extend the census. UmeTrack and MANO rows leave the reader keyed
by device time; quality arrays also use device time. Ordering must be strictly
increasing, per stream for quality flags and per object for poses. Duplicate
and decreasing stamps raise. Missing pose rows stay missing.

## Layers and entities

Device facts live in one `DeviceSpec` table. Aria and Quest configs share
`Hot3dConfig` and keep their existing CLI and catalog names.

Six layers share the recording ID. Base carries capture properties and the
default blueprint; projections carries its derivation properties. The layout
has a 3D world view, orbital eye, and an ego-camera column. The 3D view (and
the card's) has camera 0 as its origin, with the eye over its shoulder. It does not
use the rig: the GT device frame differs between sequences (Quest
`P0003_cae067da`'s camera 0 looks along the device's -x, most along +x), so an eye
fixed in the rig frame pointed away from the hands there. Each fisheye pane
shows only its video and `coco133_uv_projected`. It hides 3D hands, meshes and
objects because the viewer's pinhole cannot project them through a fisheye lens.
2D is projected only: HOT3D ships no 2D keypoints, so there is no
`coco133_uv`.

| Layer | Content |
| --- | --- |
| base | Videos, cameras, headset poses and Aria IMUs |
| hand_pose | 3D keypoints, model parameters and quality flags |
| hand_mesh | Skinned UmeTrack hands |
| projections | Derived full-lens 2D keypoints per camera |
| object_pose | Native object transforms |
| object_mesh | Native object geometry |

- **base:** native-rate videos encoded through the shared AV1 NVENC writer
  (CQ 36, GOP 60, no B-frames, RGB retained), GT rig poses and Aria IMUs.
  Every HOT3D camera stream stores JPEG. `dataforge.vrs.VrsImageReader` reads the raw
  JPEG block of each image record straight from the VRS container (no pyvrs: it has no
  linux-aarch64 wheel), seeking to the record offsets the conversion's one
  `VrsFile` header scan indexed; each record's DataLayout `capture_timestamp_ns` must equal the
  stamp `VrsImageReader.capture_timestamps` read for the same index, and the
  record count must equal the stream's (a preview reads only its prefix). The recorder
  keeps a record lz4- or zstd-compressed when that is smaller (Aria `P0015_179e1b84` has one
  zstd RGB record); the reader inflates it with pyarrow's codec. `dataforge.jpeg.decode_jpeg_frames` decodes them with
  TurboJPEG to the JPEG's own planes (gray, or YUV 4:2:0 for RGB) on 8 threads per camera;
  ffmpeg rotates them, maps the JPEG's full-range YUV to limited range and encodes.
  Gray streams are byte-identical to the old RGB/gray path; RGB skips the old
  YUV→RGB→YUV round trip (chroma within 19 levels, mean 0.6).
  `parallel_clips` runs camera jobs with a separate reader per job and
  yields clips for logging in camera order. Frame counts are checked.
  Quest's missing headset poses get NaN transforms, never nearest-neighbour
  interpolation, head clamping or carry-forward.
- **hand_pose:** `Points3DWithConfidence` from UmeTrack FK, plus the source
  model parameters and quality scalars. HOT3D ships no measured landmarks.
  Profile coordinates are millimetres; wrist inputs and output geometry are
  metres. Right-hand mirroring uses the shared SHOW3D UmeTrack math.
  Present hands retain shipped confidence (currently 1.0 in the inspected
  corpus); absent hands have NaN positions and confidence 0.0. Uncovered COCO
  slots are also NaN/0. The Assembly-Hands mapping derives thumb-base slots
  92/113 as wrist–thumb-CMC midpoints and copies wrist slots 91/112 into 9/10.
  UmeTrack palm landmark 20 is unused. Missing parameters are explicit NaNs.
  MANO stays 15 PCA values, not a padded 45-value vector. Stamp-zero MANO and
  quality rows are dropped and counted in stdout. MANO is dense on the census,
  with NaNs where its own stamped rows are missing. Quality entities use the
  scene camera index and retain the VRS stream ID as a static field. Duplicate quality stamps
  from distinct cameras remain distinct stream rows.
- **hand_mesh:** UmeTrack skinning in bounded batches; missing/untrusted hands
  get empty vertex rows so no old hand mesh remains visible. MANO is not drawn.
  The dispatcher loads the hand profile and evaluates FK once for both hand layers and projections.
- **projections:** the same dense world `coco133_xyz` rows projected with each
  rotated camera's full FISHEYE624 model, including thin-prism terms, through
  the exact GT headset pose at each label stamp. Pixels live at
  `<pinhole>/coco133_uv_projected` on `video_time` and `frame_index`.
  Missing joints or headset poses, points behind the camera, and rejected
  projections are NaN with confidence 0.0; accepted joints keep 3D confidence.
  No clamping or interpolation occurs. Static properties are
  `property:projections:derived_from="coco133_xyz"` and
  `property:projections:camera_model="FISHEYE624"`. No-GT sequences remain base only.
- **object_pose:** exact native-ID transforms; a present row has confidence
  1.0 because the source has no confidence column. A missing row has confidence
  0.0 and an invalid transform. No temporal pose interpolation occurs.
  Rig, wrist and object poses use the shared dense pose writer. Object
  invalidation is opt-in; the default shared behavior for SHOW3D and HO-Cap
  remains sparse. Object pose and mesh layers have separate writers.
- **object_mesh:** native HOT3D GLBs, with `KHR_texture_transform` stripped
  in memory using the shared utility. Other GLB chunks and node transforms
  remain intact. This layer owns no object transforms. Albedo alpha is zero
  when a pose is missing/untrusted.

`frame_limit=N` keeps the first N frames of each camera and all label stamps
through the latest Nth camera stamp. It writes into
`<output_root>/preview-firstN/`, apart from full recordings. Full conversion
retains IMU samples before and after the image span; previews cut only the end.

## Differences from simplecv

| Difference | Raw evidence / corrected audit defect |
| --- | --- |
| Keep every Aria hand row | 5476 rows for 1827 framesets in `P0001_4bf4e21a`: RGB, right SLAM, left SLAM (12 ns later); occasional shared SLAM stamp. Simplecv kept only nearest RGB rows. |
| Exact timecode join | Mapping offsets vary by 0.93 ms; labels must match mapping keys, not just row counts. |
| Missing hands are NaN/0 | Absent hand keys and empty rows are explicit; simplecv carried landmarks forward. |
| MANO uses its own stamps | Quest adds an invalid stamp-zero row and sometimes omits another row; UmeTrack row indices cannot select MANO. Hand keys stay 0=left, 1=right. |
| Sparse headset gaps stay missing | Quest iteration sequence has 13 frame gaps; simplecv nearest-neighbour/head clamping fabricated poses. |
| Objects, quality, IMU and model parameters retained | These files/streams were omitted by simplecv's recording writer. |
| Native unshifted video clock | Simplecv used re-encoded CFR MP4 PTS and rebased to zero. Container PTS here only locates encoded samples; Rerun sample times come from VRS. |
| Full-lens derived 2D | Simplecv projected with Fisheye62 (thin-prism dropped) into `coco133_uv`. We use each camera's full FISHEYE624 at the separate derived entity `coco133_uv_projected`; fisheye panes hide 3D content. |
| GT camera calibration | Both devices use shipped `camera_models.json`; Aria no longer reads MPS online-calibration row zero. |

Parity sequences are Aria `P0001_4bf4e21a` and Quest `P0002_5a9cfa51`.
Golden tests read the simplecv reference RRDs under
`$DATAFORGE_HOT3D_REFERENCE_ROOT/hot3d-<device>/`. Reference times
are shifted by the first primary VRS capture stamp (Quest
`46201933333333` ns); Aria matching allows the documented 1 ns difference.
Raw hand rows determine expected joint presence before coordinate comparison.
Missing or extra joints fail unless reference-only joints belong to a hand
absent in the raw row (the documented simplecv carry-forward defect). The gate
prints unmatched reference and census stamp counts, plus carried joint counts.
The gate is maximum error ≤0.0001 m, with >90% of primary frames compared.
Extra Aria rows are expected.
A second test appends exact rest landmarks as mesh probes with their source
skinning weights, checking mesh and FK world coordinates; landmarks are not
assumed to be surface vertices. Object placement checks logged transforms on
the native mesh's POSITION bounds and checks preserved GLB bytes.

Integration tests encode all layers for 60 frames on both devices, verify native
video stamps and layer ownership. A 30-frame preview checks projection entities,
properties, finite rows and rotated image bounds. Tests also check rotated gray/RGB output and no
B-frames. Missing assets produce skips naming the path. The driver runs these tests and the golden
tests on the staged captures (`dataforge-dev gate`).

Pixel evidence (headless Rerun 0.38.1, all six layers, default blueprint), from the local sample files:

- Aria `P0001_550ea2ac` frame 2093: [full](https://pablos-4800gt.ilish-ruler.ts.net:8768/exoego-migration/evidence/hot3d-aria-sample-P0001_550ea2ac-f2093-default-blueprint.png),
  [RGB pane zoom](https://pablos-4800gt.ilish-ruler.ts.net:8768/exoego-migration/evidence/hot3d-aria-sample-P0001_550ea2ac-f2093-rgb-projections-zoom.png),
  [SLAM-left zoom](https://pablos-4800gt.ilish-ruler.ts.net:8768/exoego-migration/evidence/hot3d-aria-sample-P0001_550ea2ac-f2093-slam-left-zoom.png).
- Quest 3 `P0002_273c2819` frame 1722: [full](https://pablos-4800gt.ilish-ruler.ts.net:8768/exoego-migration/evidence/hot3d-quest3-sample-P0002_273c2819-f1722-default-blueprint.png),
  [left pane zoom](https://pablos-4800gt.ilish-ruler.ts.net:8768/exoego-migration/evidence/hot3d-quest3-sample-P0002_273c2819-f1722-left-projections-zoom.png),
  [3D zoom](https://pablos-4800gt.ilish-ruler.ts.net:8768/exoego-migration/evidence/hot3d-quest3-sample-P0002_273c2819-f1722-3d-zoom.png).

In every camera pane `coco133_uv_projected` sits on both hands.

## Parity with simplecv

Measured 2026-09-25 on pablo-dl-server: simplecv `main` @ 34ee7f4c against this converter
(`1+fb2576abcf9d`, prod env) on Aria `P0001_4bf4e21a` and Quest 3 `P0002_5a9cfa51`. The reference is
simplecv's own rrds; a fresh simplecv run on local copies reproduces them (identical stamps and
NaN pattern, keypoints within 2.4e-7 m). Full report and scripts:
`/tmp/fleet-artifacts/exoego-migration/runs/hot3d-parity.md`.

| recording | matched rows | joints in both | max joint distance | joints only in one side | camera centres (max) | orientation beyond the 90° display turn |
| --- | --- | --- | --- | --- | --- | --- |
| hot3d-aria__P0001_4bf4e21a | 1827 of 1827 | 80,124 | 2.4e-7 m | 0 | 13 µm | ≤5.6e-6° |
| hot3d-quest3__P0002_5a9cfa51 | 3650 of 3650 | 160,204 | 3.6e-7 m | 0 | 0.26 µm (3637 frames) | ≤4.9e-6° |

The gate is 1e-4 m. Every other difference is a corrected simplecv defect or a documented choice
(table above): the dropped Aria SLAM-stamp rows, NaN confidences, the rebased CFR clock, the 13
fabricated Quest poses, MPS vs GT calibration (≤0.03 px, ≤13 µm), the cw90 image rotation, MANO
drawn vs kept as data, and reprojected `coco133_uv` vs the full-lens `coco133_uv_projected`.
Informative 2D check: Quest projections agree with simplecv's to 5e-4 px. Aria differs by 0.3–2.5 px
because simplecv drops the thin-prism terms. Points outside the lens model's valid field of view are
NaN here; simplecv projects them anyway.

## Timing

Conversion uses `dataforge.timing` fetch, transcode and per-layer write stages; the convert CLI
appends `<output_root>/timing/convert.jsonl`. Registration uses
`<output_root>/timing/register.jsonl`. Read with `load_records` and `ConvertRecord` /
`RegisterRecord`.

### Baseline against simplecv (2026-09-25, pablo-dl-server, AV1 NVENC)

Both run in their prod envs on local copies of the same raw files, one at a time under the shared
GPU lock. simplecv = `preprocess_hot3d.py` (VRS → AV1 mp4) + `batch_raw_to_rrd.py hot3d`, wall
time including two pixi start-ups; its internal timers give 6.1 s (Aria) and 8.8 s (Quest).
dataforge = the convert record's `total_s` for all six layers.

| recording | capture s | simplecv s | simplecv s/capture-min | dataforge s | dataforge s/capture-min | dataforge transcode s | output (simplecv / dataforge) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hot3d-aria__P0001_4bf4e21a | 60.9 | 9.4 | 9.3 | 8.4 | 8.3 | 3.6 | 86 / 165 MB |
| hot3d-quest3__P0002_5a9cfa51 | 121.6 | 12.1 | 6.0 | 7.3 | 3.6 | 4.3 | 140 / 191 MB |

**Soft gate: met** after the TurboJPEG decode path (dataforge rows above; all six layers,
prod env, pablo-dl-server, 2026-09-25). Before it, dataforge took 17.9 s (17.7 s/capture-min,
transcode 12.9 s) on Aria and 17.4 s (8.6, transcode 14.3 s) on Quest 3: every JPEG went through
projectaria-tools to an RGB/gray array (Aria RGB alone: 7.3 s for 1827 frames; one Quest camera:
5.5 s for 3650 frames) before ffmpeg rotated it. Now the raw JPEG blocks come straight from the
VRS records and TurboJPEG decodes them to planes on 8 threads per camera (Aria RGB 275 → 1,724
frames/s; Quest camera 630 → 4,700 frames/s, CPU only). ffmpeg still rotates: rotating the planes in
NumPy measured slower (0.21 vs 0.17 s per 100 RGB frames). dataforge also writes more than simplecv:
hand meshes (0.7–1.5 s), projections (1.0–2.1 s), IMU, objects.

### Projections after the SDK replacement (2026-09-26, pablo-dl-server, prod env)

`project_to_calibration` now calls simplecv's `fisheye624.project` instead of
projectaria-tools' `project` (bit-identical output). `write:projections` on the parity
recordings: the parity baseline (converter `1+d7cfa21cbdc5`, SDK), the post-replacement
parity run f2 (`2+7c4349d172f6`), and three `--force` conversions at `2+f3f21332cb82` on a
shared host (load average ~27 on 32 cores, GPU 95 % busy with other work).

| recording | capture s | SDK s | f2 s | loaded host, median (range) s |
| --- | --- | --- | --- | --- |
| hot3d-aria__P0015_179e1b84 | 33.8 | 1.06 | 1.08 | 1.47 (1.40–1.73) |
| hot3d-quest3__P0003_cae067da | 62.8 | 0.36 | 0.39 | 0.56 (0.43–0.69) |
| hot3d-quest3__P0003_01e416d3 | 124.4 | 0.63 | 0.72 | 0.96 (0.95–1.28) |

The swap did not make the layer faster. Wrapping `project_to_calibration` shows it takes
93–96 % of `write:projections`; its cost is the per-joint world→camera transform loop,
kept per joint because a batched product sums in another order and would change the
output bytes, not the lens model.

### Sample conversions (2026-09-25, prod env, converter `1+48f64eeefd42`)

The 16 samples re-converted after the TurboJPEG decode path and the follow-up review (v2); the
v1 column is the first sample run (`1+fb2576abcf9d`, projectaria-tools decode). compare_layers at
atol 0 finds every v2 layer equal to v1 except the Aria RGB video samples
(`/world/rig_00/cam_00/pinhole/video`): the RGB stream now reaches NVENC as the JPEG's own 4:2:0
planes instead of a YUV→RGB→YUV round trip. The SLAM and Quest 3 videos are byte-identical.

| recording | capture s | total s | s/capture-min | v1 s/capture-min | transcode s | bytes (6 layers) |
| --- | --- | --- | --- | --- | --- | --- |
| hot3d-aria__P0001_550ea2ac | 130.2 | 15.7 | 7.2 | 16.0 | 7.3 | 357.9 MB |
| hot3d-aria__P0001_624f2ba9 | 124.7 | 17.1 | 8.2 | 17.1 | 6.6 | 327.7 MB |
| hot3d-aria__P0001_8d136980 | 127.5 | 15.7 | 7.4 | 16.2 | 6.6 | 310.6 MB |
| hot3d-aria__P0001_9c030609 | 126.1 | 17.4 | 8.3 | 17.3 | 6.8 | 349.1 MB |
| hot3d-aria__P0001_a68492d5 | 124.6 | 17.7 | 8.5 | 17.3 | 7.1 | 352.6 MB |
| hot3d-aria__P0001_a9d6c83d | 128.8 | 14.6 | 6.8 | 15.9 | 6.8 | 308.3 MB |
| hot3d-aria__P0002_2ea9af5b | 121.3 | 13.5 | 6.7 | 15.8 | 6.3 | 302.8 MB |
| hot3d-aria__P0002_65085bfc | 119.6 | 13.5 | 6.8 | 15.8 | 6.3 | 294.8 MB |
| hot3d-quest3__P0002_1464cbdc | 132.7 | 8.2 | 3.7 | 11.3 | 5.0 | 304.7 MB |
| hot3d-quest3__P0002_273c2819 | 121.3 | 7.1 | 3.5 | 8.6 | 4.3 | 170.6 MB |
| hot3d-quest3__P0002_45904c71 | 123.7 | 7.0 | 3.4 | 8.5 | 4.0 | 180.8 MB |
| hot3d-quest3__P0002_75103f48 | 121.4 | 7.2 | 3.5 | 8.3 | 4.3 | 188.1 MB |
| hot3d-quest3__P0002_a2f1b530 | 56.4 | 3.3 | 3.5 | 8.9 | 2.0 | 88.8 MB |
| hot3d-quest3__P0002_af0d3d4a | 101.7 | 5.9 | 3.5 | 8.7 | 3.5 | 158.2 MB |
| hot3d-quest3__P0002_c3aec89e | 137.5 | 7.6 | 3.3 | 8.2 | 4.3 | 218.0 MB |
| hot3d-quest3__P0003_3fb19e29 | 62.1 | 3.7 | 3.6 | 9.7 | 2.3 | 97.9 MB |

The Aria samples run at 6.7–8.5 s per capture-minute (v1 15.8–17.3), the Quest 3 samples at
3.3–3.7 (v1 8.2–11.3). Registration time is added when the samples are registered.

## Known gaps

- Fisheye panes show no 3D hands, meshes or objects. A later rectified-video layer
  could let object meshes appear correctly in camera panes.
- Not ingested yet: 2D boxes, segmentation masks, dense MPS trajectories, MPS
  calibration and semi-dense points, eye gaze (see the raw inventory).
- The 130 test-split sequences have no GT and convert to the base layer only.
