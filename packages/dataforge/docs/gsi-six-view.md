# GSI Egocentric Six-View

## Source

- GSI's partner edition "Egocentric Six-View | 10h": edition `01a0f166-7994-7b43-a622-a325541c4356`, release
  `2026-09-v2`, 1,685 episodes, 10.3 h, 174 GB. Private: GSI shares it with a partner sign-in (username
  `gsi-ots-10h`, password handed over separately). dataforge reads both from `GSI_PARTNER_USERNAME` and
  `GSI_PARTNER_PASSWORD`, which live in `~/.secrets.env` and nowhere else.
- Catalog dataset `gsi-six-view`; one segment per episode, recording id `gsi-six-view__<episode_id>`.
- GSI ships each episode as Rerun recordings already (`gsi.ots.customer-rrd.v2`, written by rerun-sdk 0.37.1, application
  `gsi_off_the_shelf`, recording id = episode id). `gsi-six-view` repacks them into the exoego:v2 layout without
  decoding a video: lenses move GSI's cameras, pinholes, H.265 samples and SLAM pose; the hands are read column-wise,
  moved to the world frame and written through the shared hand helpers.
- `property:capture:*` on base: `category` (GSI's caption task family, from the manifest), `num_cameras` (6),
  `num_frames` (GSI's `n_frames`), `camera_names` (GSI's view of each `cam_NN`), `source_resolution`, `gsi_edition`,
  `gsi_source_release`, `gsi_rrd_contract`, `gsi_privacy_status` (`PRIVATE_INTERIM_EXISTING_BLUR`: faces are blurred)
  and the shipped files' `hands_rrd_sha256` / `slam_rrd_sha256`. GSI's own `property:episode:*` (caption, duration,
  device, source frame range, `start_ns`) is kept as shipped, and so is its `RecordingInfo` start time.
- `property:gsi_calibration:*` on base: the `/meta/calibration` fields no camera entity states: the eye and front
  stereo rectification (`*_P1`, `*_P2`, `*_R1`, `*_R2`, `*_Q`, `*_T_1_0`, `*_baseline`, `Q_frame`), the IMU
  extrinsics and time shifts (`*_T_cam_imu`, `*_timeshift_cam_imu`, `side_extrinsic_source`), `body_frame` and
  `frame_version`. `K`, `resolution`, `views`, `flu_from_opt`, `P_view_from_left_front`, `T_view_from_left_front` and
  `T_view_optical_from_left_front` are left out: the pinholes, `rig_T_cam` and `camera_names` carry them.

## Get the raw data

```bash
source ~/.secrets.env
# rrds go to data/dataforge/rrd in the package; DATAFORGE_OUTPUT_ROOT overrides it.
R="$HOME/datasets/gsi-six-view"   # raw downloads: fast storage with room (174 GB at peak)
pixi run -e dataforge --frozen dataforge-download --list-remote gsi-six-view --root "$R"   # every episode, from the manifest
pixi run -e dataforge --frozen dataforge-download gsi-six-view --root "$R" --sequences <episode_id> ...
pixi run -e dataforge --frozen dataforge-download gsi-six-view --root "$R"                  # the whole edition
pixi run -e dataforge --frozen dataforge-convert gsi-six-view --root "$R"                   # --keep-download leaves the files for another reader
pixi run -e dataforge --frozen dataforge-register --catalog-url <url> gsi-six-view --root "$R"
```

GSI's API takes three calls, read from GSI's CLI (`gsi` 0.2.2), which dataforge does not install: partner sign-in for
a 24 h token, the signed manifest link, and pages of 25 episodes whose files carry a sha256 and a signed Cloudflare R2
link that lives an hour. The API has no per-episode query, so `--sequences` pages through the listing until every
selected episode has gone by. Every file is verified against the listing's size and sha256 before it takes its name;
a file already on disk and matching is skipped. Download fetches what is requested whatever is already
converted, so a converted episode can be fetched again and rebuilt with `dataforge-convert --force`;
`--skip-converted` leaves out episodes whose layers are all published (a whole-edition top-up after converts deleted
their downloads).
A failing link is fetched once more from a freshly signed page. R2 links answer only GET (HEAD is 403), so this
dataset streams them itself instead of using `transports.http_fetch`. Measured from pablo-dl-server: 19.8 MB/s, so
the whole edition takes about 2.4 h.

`convert` deletes an episode's two files once all of its layers are published, unless `--keep-download`; `manifest.json` stays. Put
`--root` on fast storage with room: the download peaks at the whole edition's 174 GB.

## Raw inventory

GSI ships `manifest.json` and two Rerun recordings per episode. Paths after a recording's name are its entity paths.
`<view>` is one of `left_front`, `right_front`, `left_eye`, `right_eye`, `left_side`, `right_side`.

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ⚠️ | `manifest.json` | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `property:capture:*`: `category`, `gsi_source_release`, `gsi_rrd_contract`, `gsi_privacy_status`, `hands_rrd_sha256`, `slam_rrd_sha256`; file paths and sizes only drive the download; caption, duration and view count repeat `hands.rrd` |
| ✅ | `<episode>/hands.rrd: /camera/<view>/image`, `VideoStream` | H.265 (`hev1`), 30 fps | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` (H.265) | `/world/rig_00/cam_NN/pinhole/video`, samples unchanged; the retime map nulls GSI's `is_keyframe=false` cells, so only keyframes carry the flag |
| ✅ | `<episode>/hands.rrd: /camera/<view>/image`, `Pinhole` | static | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `Pinhole` | `/world/rig_00/cam_NN/pinhole`: K, resolution and image-plane distance as shipped, `camera_xyz` FLU → RDF |
| ✅ | `<episode>/hands.rrd: /camera/<view>`, `Transform3D` | static | base | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `/world/rig_00/cam_NN`: `rig_T_cam` between RDF frames (see Frames) |
| ✅ | `<episode>/hands.rrd: /hand/<side>/keypoints3d`, `Points3D` | 30 Hz, per frame | pose · projections | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Points3DWithConfidence` (custom) · <img src="media/icons/view_2d.svg" width="14" alt="2D"> `Points2DWithConfidence` (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `/world/gt/coco133_xyz` slots 91-132, world frame; `projections`: `cam_NN/pinhole/coco133_uv_projected`; joint 0 is the translation of `/world/gt/hands/<side>/wrist` |
| ⚠️ | `<episode>/hands.rrd: /hand/<side>/vertices`, `Mesh3D` | 30 Hz, per frame | hand_mesh | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Mesh3D` | `/world/gt/hands/<side>/mesh`, world frame, shared hand albedo, on usable frames only; GSI's per-row normals and triangle copies dropped |
| ✅ | `<episode>/hands.rrd: /hand/<side>/mano`, `AnyValues` | 30 Hz, per frame | pose | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped · <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `/world/gt/hands/<side>/mano` as shipped (rig frame); `is_usable` → `/world/gt/hands/<side>/confidence`; `global_orient` → rotation of `/world/gt/hands/<side>/wrist` |
| ⚠️ | `<episode>/hands.rrd: /meta/calibration`, `AnyValues` | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `property:gsi_calibration:*`; `K`, `resolution`, `views` and the view transforms left out: the cameras state them |
| ❌ | `<episode>/hands.rrd: /`, `AnnotationContext` | static | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`AnnotationContext`* | Replaced by the shared COCO-133 context |
| ✅ | `<episode>/hands.rrd: /` `ViewCoordinates`, `/__properties` | static | base | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `ViewCoordinates` · <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `ViewCoordinates` FLU (GSI's world); `property:episode:*` and the `RecordingInfo` start time as shipped; the recording name is dataforge's |
| ✅ | `<episode>/slam.rrd: /slam/rig`, `Transform3D` | 30 Hz, per frame | base | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `LineStrips3D` | `/world/rig_00` `world_T_rig` (the rig frame turned to RDF), dense `mat3x3` rows with a NaN row on a frame SLAM skips; its two `capture_time`-only rows are dropped; the whole path and the trail (one row per camera frame) are drawn from it |
| ❌ | `<episode>/slam.rrd: /slam/path`, `LineStrips3D` | static | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`LineStrips3D`* | Base draws the whole path at `/world/runs/slam/trajectory` from the pose track, a point per camera frame (`path_indices`); GSI's path is the same per-frame track ([gsi-robocap.md](gsi-robocap.md#frames)) |
| ✅ | `<episode>/slam.rrd: /slam/index`, `/slam/meta`, `AnyValues` | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | `/world/runs/slam/{index,meta}`: `frame_idx`, `t_ns`, `matched`, `n_poses` arrays and a `json` string, as shipped |
| ❌ | `<episode>/slam.rrd: /camera`, `/hand`, `Transform3D` | 30 Hz, per frame | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Transform3D`* | The same pose as `/slam/rig` (convert checks it for `/hand`) |
| ❌ | `<episode>/slam.rrd: /slam/trail`, `LineStrips3D` | 30 Hz, per frame | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`LineStrips3D`* | A rolling window precomputed on every row (the last 29 segments, about 1 s); base logs one row per camera frame at `/world/runs/slam/trail` instead (one per pose: GSI's SLAM is per frame), which the blueprints show through the shared 10 s window |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

**Archetype check:** GSI's MANO record (`/hand/<side>/mano`) is untyped `AnyValues`; it needs a typed archetype with
named fields. The SLAM frame index (`/slam/index`) and the SLAM metadata (`/slam/meta`, a JSON string) are untyped
`AnyValues`; the index needs a typed table, the metadata typed properties. Every other row uses a matching typed archetype.

## Clocks

- `video_time` = GSI's `capture_time` minus the episode's `start_ns` (its first frame), so 0 at frame 0.
- `capture_time` (GSI's device duration, ns) stays on every base row; `frame` becomes `frame_index`.
- `source_frame` is dropped: it is `frame_index` plus `property:episode:source_frame_start`.
- The derived layers carry `video_time` and `frame_index`.

## Frames

- GSI's rig frame is left_front's FLU body frame (`/camera/left_front` is the identity), and its cameras are FLU too
  (`Pinhole:camera_xyz` = FLU). exoego:v2 asks for RDF cameras and an identity reference camera, so the rig frame
  becomes left_front's RDF frame: `world_T_rig` = GSI's pose · `FLU_R_RDF`, `rig_T_cam` = `FLU_R_RDF`ᵀ · GSI's ·
  `FLU_R_RDF`, `camera_xyz` = RDF. Every camera keeps its world pose (`test_every_camera_keeps_gsis_world_pose_in_an_rdf_frame`).
- `slam.rrd` gives `/camera` and `/hand` the same pose on every frame, so GSI's hands live in its rig frame; convert
  moves them to the world with that pose and refuses an episode where `/hand` and `/slam/rig` differ.
- GSI's SLAM can skip a single frame while the video and hands go on (2 of the 1,685 episodes: frame 115 of
  `ep_v1_0afe40df…`, frame 147 of `ep_v1_23887c95…`). Per exoego:v2 that frame gets a NaN `world_T_rig`, so the rig
  and its frustums disappear for it (the follow view, rooted at the rig, is blank for that frame); it has no world
  keypoints, wrist, mesh or trail segment, but keeps its `projections`, which need no SLAM. The count is
  `property:capture:slam_missing_frames`.
- Each pinhole is the calibration's `K` for its view, not the rectified `P1`/`P2`, and the shipped videos are
  undistorted (straight lines stay straight), so the panes project the meshes live through the pinholes and the
  `projections` layer uses the same pinholes.

## Layers and entities

- `base`: the rig node (`schema_version`, `reference` = `cam_00`, `num_cameras`), six cameras (`name` = GSI's view,
  `kind`, `camera_model` = `pinhole`, source keys), pinholes, H.265 samples, `world_T_rig`, the whole path
  and the trail, both from the pose track by the camera-frame rule.
- `pose`: `/world/gt/coco133_xyz` (GSI's 21 joints per hand in COCO-133 slots, nothing derived, confidence 1.0 for
  every finite joint: GSI ships no score), `/world/gt/hands/<side>/{confidence,wrist,mano}`. `confidence` is GSI's
  `is_usable`; `wrist` puts joint 0 at the MANO `global_orient`; `mano` keeps GSI's record (rig frame).
- `hand_mesh`: GSI's skinned MANO vertices in the world frame, on the frames GSI marks usable.
- `projections`: `coco133_uv_projected` of every view, through its pinhole, NaN off the image.
- The base streams GSI's chunks in one pass, in GSI's own layout (already GOP-sized, 66-132 samples a chunk): nothing is
  materialized or re-chunked, so each video byte is read once and written once. GSI logs `is_keyframe=false` on every
  non-key sample, which Rerun rejects (the flag is a sparse marker); the retime map nulls those cells, so only the
  keyframes carry the flag (on the 100 smoke-100 episodes, the same flags `fix_keyframe` derived from the H.265 samples).
  The retime is a chunk map rather than a lens: in Rerun 0.44 no lens or chunk call reads, renames or drops a timeline.
- Default blueprint: the hands, frustums with their videos, the path (thin, dim) and the last 10 s of trail
  (`blueprints.trail_window_range`) in a view that rides the rig, beside the six
  views in eye, front and side pairs; each view shows its video, its `coco133_uv_projected` and both meshes. Table
  card: the same 3D view without videos beside left_front.
- GSI's H.265 makes ffmpeg skip SEI NALUs (type 39) and, after a seek, an IDR slice header (type 5). GSI's untouched
  files log the same warnings; every view still renders.

## Differences from simplecv

None: simplecv never read this dataset.

## Parity with simplecv

Not applicable.

## Timing

pablo-dl-server, 2026-11-08, 11 episodes (the smallest, largest, shortest, longest and densest plus one per five
categories), prod env, NAS SSD tier: 0.6–7.6 s per episode (24.6 s for all 11, 1.72 GB, against 1.95 GB shipped:
GSI repeats the triangle list and normals on every mesh row). The whole edition converted in one run on 1e1a9acac:
1,683 of 1,685 episodes; the other two (SLAM dropouts) convert since b4cc226d4. Download: 21.5 MB/s, about 2.3 h for the whole edition.
