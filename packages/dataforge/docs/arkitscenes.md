# ARKitScenes

![ARKitScenes: the ARKit mesh with the 3DOD boxes and the iPad's trail in 3D, beside the wide, ultrawide, depth and confidence views](media/datasets/arkitscenes.webp)

*`arkitscenes__48017950` at 30 s, default (landscape) layout: the ARKit mesh, the 3DOD boxes and the iPad's path in
the Overview and the chase view (left); wide, ultrawide, ARKit depth and confidence (right); the IMU (bottom).*

## Source

- Apple's ARKitScenes release (raw part), `https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw/`:
  5,071 captures of an iPad Pro listed in `metadata.csv`, public, no access gate. No revision pin exists: the CDN serves
  one version (`property:capture:source_revision` names it).
- Catalog `dataforge.<tier>.arkitscenes`; recording and segment id `arkitscenes__<video_id>`. Moved from
  `packages/arkitscenes-download` (ingest), whose segments used the bare `<video_id>` and catalog `arkitscenes-v2`.
- Capture properties (`property:capture:*`): `video_id`, `visit_id` (absent where `metadata.csv` says `NA`), `split`,
  `orientation` (`portrait`/`landscape` after the bake), `orientation_quarter_turns_ccw`, `pose_source`,
  `uptime_epoch_seconds` (the ARKit uptime of `video_time` zero), `source_revision`, `clock_source`,
  `source_resolution`, `num_frames` (wide frames), `num_cameras` (2: the video cameras). `property:quality:*`:
  `pose_fit_translation_rms_m`, `orientation_ambiguous`. `property:faro:has_scans`.
- Camera sources (`log_camera_source`): wide 1920×1440 and ultrawide 640×480, before the bake; `video_codec` `av1`,
  `cq` 30, `gop` 60 (1 s wide, 6 s ultrawide). The ARKit depth camera `cam_02` (256×192) has no video, so no source keys.

## Get the raw data

```bash
pixi run -e dataforge --frozen dataforge-download arkitscenes                       # metadata.csv + every capture
pixi run -e dataforge --frozen dataforge-download arkitscenes --sequences 47430408  # selected video ids
```

- `download` fetches `metadata.csv` and, per capture, the eight assets `convert` reads (`ASSETS`: the MOV, the 3DOD
  annotation and mesh, `lowres_wide.traj`, and the `confidence`, `lowres_depth`, `lowres_wide_intrinsics` and
  `ultrawide_intrinsics` zips, extracted and deleted). About 0.3-1.2 GB a capture. It skips the 24 captures Apple never
  released a mesh, annotation and trajectory for. `--list-remote` is not supported (the CDN has no listing).
- Every pending asset of the selection gets a `HEAD` (32 at a time), then goes through `transports.iter_verified_many`
  over 32 streams, each range bound to its `ETag`; each zip is extracted as it lands. A present file or extracted folder is
  skipped; an interrupted file restarts.
- `--base-only` (on `download`, `convert` and `tier`) rebuilds the base layer alone: it fetches the MOV, the trajectory and the
  `lowres_depth`, `lowres_wide_intrinsics` and `ultrawide_intrinsics` zips, keeps the zips packed (the base reads the depth
  file names and the pincam values straight from them) and writes no other layer. About 18,000 fewer files a capture to
  extract and delete; the mesh, annotation and confidence are not fetched.
- Zips are extracted in a child process. A converted capture's raw folders that convert read whole are deleted in one call.
- Raw root `ArkitscenesConfig.root` (default `paths.raw_root() / "arkitscenes"`, `--root` or `DATAFORGE_RAW_ROOT`),
  laid out as Apple's `raw/`: `metadata.csv` and `<fold>/<video_id>/`. `convert` deletes a converted capture's files
  unless `--keep-raw`; `metadata.csv` stays.

## Raw inventory

Paths are relative to `<fold>/<video_id>/`; `.mov` tracks are named by stream index.

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `metadata.csv` | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `split`, `visit_id`, `faro:has_scans`; `sky_direction` only printed (gravity decides the bake) |
| ✅ | `<video_id>/<video_id>.mov` track 0, HEVC 1920×1440 | 60 Hz | video_wide | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `/world/rig_00/cam_00/pinhole/video`, turned upright, AV1 NVENC cq 30 |
| ✅ | `.mov` track 2, HEVC 640×480 | 10 Hz | video_ultrawide | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (AV1) | `/world/rig_00/cam_01/pinhole/video` |
| ✅ | `.mov` tracks 1, 3 (mebx `OriginalTimestampWhenWrittenToFile`) | per frame | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | Clock recovery (see Clocks); `uptime_epoch_seconds` |
| ✅ | `.mov` track 4 (mebx `visionTransform`) | 60 Hz | base | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `/world/rig_00` at every wide frame, aligned to `lowres_wide.traj`; falls back to the trajectory when the fit fails its gate |
| ✅ | `.mov` track 5 (mebx `extrinsicsMap`) | static | base | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `/world/rig_00/cam_01` (wide-from-ultrawide) |
| ✅ | `.mov` tracks 6, 7 (CoreMotion accelerometer, gyroscope) | 100 Hz | base | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` | `/world/rig_00/imu_00/{accel,gyro}` in m/s² and rad/s, device frame; accel as specific force (CoreMotion's sign negated, +9.81 m/s² up at rest); `rig_T_imu` the nominal iPad mount (`arkitscenes_rig.ORIGINAL_CAMERA_FROM_DEVICE`) |
| ✅ | `.mov` track 8 (CoreMotion device motion) | 60 Hz | base | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` | `/world/rig_00/imu_00/motion/attitude` (xyzw) |
| ✅ | `.mov` track 10 (lens distortion polynomial per frame) | per frame | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `PinholeWithDistortion` (custom) | Brown-Conrady fit of Apple's field on each pinhole, per frame where focus moves it (wide), static otherwise |
| ❌ | `.mov` tracks 9, 11, 12 | — | — | — | Undecoded mebx streams (9 and 12 are empty) |
| ✅ | `lowres_wide_intrinsics/<video_id>_<t>.pincam` | 60 Hz | base, depth | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `Pinhole` | Per-frame K (exoego §6.2) of `cam_02` and, scaled by 7.5, of `cam_00` |
| ✅ | `ultrawide_intrinsics/<video_id>_<t>.pincam` | 10 Hz | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `Pinhole` | Per-frame K of `cam_01` |
| ⚠️ | `<video_id>/lowres_wide.traj` | 10 Hz | base | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | The pose fallback and the reference track 4 is aligned to; the orientation bake; ultrawide sky angles. Not logged on its own |
| ✅ | `lowres_depth/<video_id>_<t>.png`, uint16 mm 256×192 | 60 Hz | depth | <img src="media/icons/view_2d.svg" width="14" alt="2D"> <img src="media/icons/view_3d.svg" width="14" alt="3D"> `DepthVideoStream` (custom) | `/world/rig_00/cam_02/pinhole/depth`: 10-bit AV1 NVENC qp 16, 6 mm codes clamped at 6.138 m, coloured in 3D by the wide video |
| ✅ | `confidence/<video_id>_<t>.png`, uint8 0-2 | 60 Hz | depth | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `SegmentationImage` | `/world/rig_00/cam_02/pinhole/confidence` with its low/medium/high `AnnotationContext` |
| ✅ | `<video_id>/<video_id>_3dod_mesh.ply` | static | gt | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Mesh3D` | `/world/gt/env_mesh`, vertex colours, front faces |
| ✅ | `<video_id>/<video_id>_3dod_annotation.json` | static | gt | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Boxes3D` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | `/world/gt/boxes` (exoego §17): centres, half sizes, quaternions, labels; `instance_id` = Apple's `uid` |
| ❌ | `lowres_wide/*.png`, `vga_wide/*.png`, `ultrawide/*.png` and their `*_intrinsics` | 10 Hz | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`EncodedImage`* | Frame dumps of the MOV videos; not downloaded |
| ❌ | `highres_depth/*.png`, `wide/*.png`, `wide_intrinsics/*.pincam` (upsampling subset) | 10 Hz | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`DepthImage`* | Laser-rendered depth for 2,257 captures; not downloaded (CA-1M's laser ground truth stacks as its own layer) |
| ❌ | `laser_scanner_point_clouds/<visit_id>/*.ply` | static | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Points3D`* | Faro scans per venue; not downloaded |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

**Archetype check:** every row uses a matching typed archetype.

## Clocks

- `video_time` is ARKit uptime minus the epoch, in nanoseconds: the MOV PTS of each camera plus its own offset,
  recovered from the mebx timestamps on tracks 1 and 3 (gated on dispersion, drift, wide/ultrawide agreement and 99 %
  of depth frames within 2 ms). The epoch is the first instant both cameras have a frame; earlier frames are dropped
  (the wide track's hidden negative-PTS pre-roll counts as one), and each stream's first sample within 0.25 s snaps
  onto it.
- Depth, confidence, intrinsics and the IMU carry their own uptime stamps (file names, CoreMotion `t`), on the same clock.
- `frame_index` counts the wide video's frames; the ultrawide, depth and confidence take the nearest wide frame.
- `clock_source` states the rule in one line.

## Layers and entities

- `base`: `/` (`RIGHT_HAND_Z_UP`, the shared annotation context); `/world/rig_00` (`kind` ego, `reference` cam_00,
  `num_cameras` 2, `world_T_rig` per wide frame); `cam_00` wide and `cam_01` ultrawide with `image_rotation_cw_deg`, the
  static `Pinhole:image_plane_distance` and the per-frame `image_from_camera` with `resolution` on each row (never static,
  exoego §6 rule 2: the 0.44 viewer draws nothing otherwise), the distortion fit (`distortion_center_xy`, `reference_dimensions_wh` beside it), the camera
  source notes (`video_codec`, `cq`, `gop`), `pinhole/sky_angle_rad`; `imu_00`. No video.
- `video_wide`, `video_ultrawide`: `cam_00/pinhole/video` and `cam_01/pinhole/video` (`VideoStream` codec, samples and
  keyframe markers, on `video_time` and `frame_index`). Video is most of the bytes and rarely changes, so rewrites of the
  base's metadata don't move it.
- `depth`: `cam_02` (`kind` depth, `rig_T_cam` identity: the depth maps are registered to the wide camera), its per-frame
  Pinhole, `pinhole/depth` (`DepthVideoStream`, `meter` 1000/6 codes per metre, `depth_range` 0-4 m in codes, the
  scale of the earlier PNG layers, chunks of 200 frames) and `pinhole/confidence`.
- `gt`: `/world/gt/env_mesh`, `/world/gt/boxes`.
- `trail` (`dataforge-trail`, `trail_rigs = (0,)`) and `preview` (`dataforge-preview`).
- Every image, K and pose is turned upright by the quarter turns measured gravity gives (`orientation_ambiguous` flags a
  spread over 20° or a mean within 10° of a 45° boundary). The IMU samples stay in the device frame.
- Base `property:convert:version` 3 (2026-12-12): before it, the accelerometer kept CoreMotion's sign (-9.81 m/s² up at
  rest) and `rig_T_imu` was fitted to that sign from gravity, about 180° off; the gyro did not follow the poses.
- Blueprints: `default` is the rig layout (Overview + Now over the mesh and boxes, wide, ultrawide, ARKit depth and
  confidence, IMU plots); the depth panes frame themselves (the depth video reports its 2D bounds, rerun-canonical
  with PR #960), so portrait and landscape captures both show whole; each base layer embeds the layout of its own
  orientation. Extras: `with CA-1M` (`/world/gt/laser/...`), `with PromptDA` (`cam_00/pinhole/pred/promptda/depth`,
  `/world/pred/promptda/mesh`), `with gauss-surf` (`/world/pred/gauss_surf/splats`); their panes stay empty until those
  layers are registered. The card shows the decimated mesh, the trail, the boxes and the wide camera with its video beside
  the wide video (the preview layer copies a card's 3D content, a mesh decimated).
- No 2D keypoints.

## Differences from simplecv

There is no simplecv loader; the earlier converter is `packages/arkitscenes-download`. Against it:

- Paths follow exoego:v2: `pinhole_lowres` became `cam_02`, `/world/arkit_mesh` and `/world/gt_boxes` became
  `/world/gt/env_mesh` and `/world/gt/boxes`; the eight layers became five (base, video_wide, video_ultrawide, depth, gt).
- Depth is a 10-bit AV1 `DepthVideoStream` instead of one PNG per frame; beyond 6.138 m it clamps to the last code, so code 1023 (1015-1023 after the lossy encode) reads as "at or beyond 6.138 m"; 4 of the 10 validation captures reach 7.5 m in 0.04-0.6 % of their pixels.
- The video is logged with dataforge's `log_video_stream(times_ns=...)` instead of a local retag.
- The mesh is read with numpy instead of trimesh. There is no software AV1 fallback.

## Parity with simplecv

None: no simplecv loader exists. The moved decoders keep their tests (`test_arkitscenes_*.py`), including the
47332195 hard case (hidden pre-roll, moving lens polynomial).

## Timing

2026-12-07 on pablo-dl-server (RTX 5090), converter `2+f9d8b9eb5031`, env `dataforge` (then named `dataforge-cuda`), the 11 validation captures
(`--processes 4 --keep-raw`), while another job held 8 NVENC/NVDEC workers on the same GPU:

- 666.7 s of capture in 133.7 s wall: 0.20x real time. Summed per-capture `total_s` 374.9 s, 33.7 s per capture-minute
  (0.36-0.73x real time per capture; the transcode and the depth encode dominate, then the distortion fit).
- Output: base 1.37 GB (both videos were still in the base then), depth 0.16 GB, gt 0.28 GB.
- `arkitscenes-download` ran its full corpus at about 0.1x real time with 4 workers; the difference here is not
  isolated from the shared GPU.
- `dataforge-trail` 12 s, `dataforge-register` 14 s (first) and 24 s (with preview), `dataforge-preview` 35 s (NVDEC).

## Known gaps

- High-res depth, frame dumps and laser scans are not downloaded.
- Streams 9 and 11 of the MOV are not decoded.
- The floor height of the chase views is a corpus estimate (1.2 m under the session origin).
