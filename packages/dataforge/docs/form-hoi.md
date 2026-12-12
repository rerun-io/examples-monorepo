# FORM-HOI

![FORM-HOI: the floor quad, the front camera depth cloud and the SOMA body in 3D, and the four colour views with SOMA over the person](media/datasets/form-hoi.webp)

*`form-hoi__2026-03-31_14-27-09_wet_floor_sign_walk_around_04` at 15.5 s: the world with the floor quad, the front camera's
depth cloud, the frustums and the SOMA body (top); the four colour views with SOMA over the person (bottom).*

## Source

- [nvidia/form-hoi](https://huggingface.co/datasets/nvidia/form-hoi) (CC-BY-4.0, arXiv 2612.15683), pinned at
  `46e25c0583db24d3d95e01a126170e8032f84bf5` (`form_hoi_source.SOURCE_REVISION`). Gated with automatic approval: the
  token in `HF_TOKEN` needs the terms accepted once on the dataset page.
- One person handles one object, filmed by four static Leopard Imaging Hawk stereo cameras (NVIDIA Nova Orin rig)
  around a 6 m area. 4,135 episodes (one uncompressed tar each, 0.23-1.87 GB, 4.5 TB), 61 objects, 22 persons, 30 Hz.
- Catalog `dataforge-form-hoi` (tiers: `dataforge-form-hoi-smoke`, `dataforge-form-hoi-small`). Recording id
  `form-hoi__<sequence_id>`, e.g. `form-hoi__2026-04-07_13-27-49_big_fish_hook_rotate_01`.
- Properties: `capture` (`num_frames`, `num_cameras` 4, `source_revision`, `clock_source`, `source_resolution`, `task` =
  the action description); `episode` (`object_id`, `object_prompt`, `person_id` (zero-padded string), `rig_name`,
  `calibration` (the calibration session), `record_datetime` (empty when `hoi_metadata.yaml` has none: the February
  2026 sessions do not record it), `failure_segments`, `failure_frames`, `valid_object_poses`).
- Camera nodes `rig_00..03/cam_00` (front, back, left, right): `source_width` 1536, `source_height` 1152,
  `video_codec` h264, `gop` 60 (re-encoded, see Clocks).

## Get the raw data

```bash
cd packages/dataforge
DATAFORGE_RAW_ROOT=/mnt/nas/ssd-8tb/datasets/dataforge-raw pixi run -e dataforge-dev dataforge-download form-hoi --sequences <sequence_id> ...
pixi run -e dataforge-dev dataforge-download form-hoi --list-remote   # every sequence with its tar size, nothing fetched
```

- `download()` reads `manifest/archives.parquet` (272 KB) at the pinned revision, fetches each selected
  `data/<sequence_id>.tar`, refuses a tar with members outside `<sequence_id>/`, extracts it under
  `<raw root>/form-hoi/` and deletes the tar. An episode whose `hoi_metadata.yaml` exists is skipped.
- Tiers: the listing groups sequences by object + task (the sequence id without its capture time and take number;
  the object id alone is only inside the tar). Smoke pins `2026-04-07_13-27-49_big_fish_hook_rotate_01` (smallest tar,
  163 frames, no failure segments) and `2026-02-20_17-04-41_blue_trash_can_drag_003` (1,071 frames, 4 failure
  segments, a February session).
- The `soma` layer is the dataset's GPU layer (`gpu_layers`): `dataforge-convert` leaves it to
  `dataforge-form-hoi-body`, which reads `soma_params.npz` from the raw. So convert keeps the raw (`gpu_reads_raw`), and
  `dataforge-tier` runs the step after convert and deletes the converted episodes' raw after it (unless `--keep-raw`).
  The tier therefore holds the whole selection's raw until the step has run, not `(ahead + 1) x batch-gb`: it prints
  the listed raw and the free space first, and refuses a selection that does not fit (small is about 310 GB of raw,
  full about 4.5 TB). Open item: a per-batch GPU step, so the raw goes batch by batch again.
- The step stops at the first episode that fails (as `dataforge-soma-x` does), unlike convert, which goes on: the tier
  then stops before register, the raw stays, and a rerun skips the episodes whose `soma` layer exists. A step that exits
  0 without writing an episode's `soma` layer also stops the tier, and that episode's raw stays.

## Raw inventory

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `videos/<view>_stereo_camera_left.mp4` | 30 Hz | `base` | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` | `/world/rig_NN/cam_00/pinhole/video`, H.264 re-encoded with 60-frame GOPs |
| ✅ | `edex` | static | `base` | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Pinhole`, `Transform3D` | `/world/rig_NN/cam_00`; the four right cameras of the stereo pairs are not released |
| ✅ | `depth/<view>_stereo_camera_left.ffv1.<sha256>.mkv` | 30 Hz | `depth` | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `DepthVideoStream` | `/world/rig_NN/cam_01/pinhole/depth`, 10-bit AV1 at 10 mm a code |
| ❌ | `depth/<view>_stereo_camera_left.h5` | static | — | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> *`AnyValues`* | encoding sidecar; its frame count and `frame_pts` are checked against the video, not logged |
| ✅ | `human_masks/<view>_stereo_camera_left.h5` | 30 Hz | `masks` | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `EncodedImage` | `/world/rig_NN/cam_00/pinhole/segmentation/human`, two-colour palette PNG at the full 1536x1152 |
| ✅ | `object_masks/<view>_stereo_camera_left.h5` | 30 Hz | `masks` | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `EncodedImage` | `/world/rig_NN/cam_00/pinhole/segmentation/object`, two-colour palette PNG at the full 1536x1152 |
| ✅ | `poses.npy` | 30 Hz | `object_pose` | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `/world/gt/objects/<object_id>`; rows `pose_valid_mask.npy` rejects are not drawn |
| ✅ | `pose_valid_mask.npy` | 30 Hz | `object_pose` | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` | `/world/gt/objects/<object_id>/confidence` (1 valid, 0 invalid) |
| ✅ | `object_mesh/output_aligned.glb` | static | `object_mesh` | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Asset3D` | `/world/gt/objects/<object_id>/mesh` |
| ❌ | `object_mesh/output_symmetry.json` | static | — | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> *`AnyValues`* | no consumer yet |
| ✅ | `ground_plane.json` | static | `floor` | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Mesh3D` | `/world/gt/floor` (a solid quad on the plane, under the rig); the coefficients and the feet-to-plane median stay on `/world/gt/ground_plane` in `base` |
| ✅ | `failure_segments.json` | intervals | `base` | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` | `/world/gt/quality/failure` (1.0 inside an interval); the intervals beside it ⚠️ untyped |
| ✅ | `hoi_metadata.yaml` | static | `base` | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | recording properties `episode` and `capture` |
| ✅ | `soma_params.npz` | 30 Hz | `soma` | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Mesh3D`, `Points3D` | `/world/gt/body/soma/{mesh,joints,params}` (SOMA-X forward) |
| ✅ | `mhr_params_mv.pt` | 30 Hz | `mhr` | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Points3D` | `/world/gt/body/mhr/{joints,params}` (the shipped keypoints and parameters) |
| ✅ | `mhr_mesh_mv.pt` | 30 Hz | `mhr` | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Mesh3D` | `/world/gt/body/mhr/mesh` (as shipped; the MHR forward of `mhr_params_mv.pt` reproduces it to 0.002 mm, an integration test) |
| ❌ | `interaction_trim.json` | static | — | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> *`AnyValues`* | trim decision; the release is already trimmed |
| ❌ | `tiled_hoi_overlay.mp4` | 30 Hz | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`VideoStream`* | upstream render of the four views |
| ❌ | `metrics/**` and `revalidation/**`: `accuracy/check_accuracy.json`, `chamfer/{human,object}.json`, `silhouette/{human,object}.json`, `object_mask/check_object_mask.json` | static | — | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> *`AnyValues`* | upstream QA outputs; their result is `failure_segments.json` |
| ❌ | `failure_segments/{export,human_source,metric_source,source}_failure_segments.json`, `interaction_trim/interaction_trim.json` | static | — | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> *`AnyValues`* | copies and inputs of `failure_segments.json` and `interaction_trim.json` |
| ❌ | `*/manifest.json`, `checkpoint/manifest.json`, `task_manifests/face_detector_manifest.json`, `label_validation/sha*` | static | — | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> *`AnyValues`* | provenance of the upstream pipeline runs |
| ❌ | `previews/<view>_stereo_camera_left_bbox.png` | static | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`EncodedImage`* | upstream QA renders |
| ❌ | `object_mesh/output.usd`, `object_mesh/visual_asset.usd`, `textures/output_aligned_texture*.png` | static | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Asset3D`* | the same object as `output_aligned.glb`, in USD; the GLB already embeds its texture |

**Archetype check:** the failure intervals beside `/world/gt/quality/failure` are untyped `AnyValues`; everything else uses
a matching typed archetype.

## Clocks

No per-frame timestamps ship. Every stream (videos, depth, masks, poses, SOMA, MHR) has `frame_count` rows and frame
`i` of each is the same instant, so `video_time` = `i / 30 s` from 0 and `frame_index` = `i`
(`clock_source`: "no per-frame timestamps shipped; frame index at the 30 Hz of every stream"). The depth sidecar's
`frame_pts` (ms) agree. Checked on the smoke segments: each base-layer video sample k decodes to raw frame k (offset 0
in all 8 views).

The colour videos carry B-frames and 250-frame GOPs; `Mp4Reader` re-encodes them (NVENC) with `gop=60`, so a seek decodes
at most 2 s per view. The depth videos have 10-frame GOPs.

## Layers and entities

- `base`: world = the front camera's OpenCV frame (x right, y down, z forward; metres), as `edex`, `poses.npy` and both
  body models give it; `/` carries `RIGHT_HAND_Y_DOWN`. Four rigs, one rectified pinhole each (`edex` is already
  undistorted), colour video, the floor plane's coefficients, failure flag, properties.
- `depth` (`form_hoi_depth`): a half-resolution pinhole `cam_01` (768x576) under each rig and its `DepthVideoStream`,
  coloured by `cam_00`'s video. Decode `depth_m = 65535 / pixel - 1` (pixel 0 = no depth), from the public pipeline code
  (`github.com/AlexWUrobot/v2d-track1`, `reconstruction/modules/v2d_common/datatypes.py`, `DepthImage`, commit
  04fba1fa); it has no free parameter. 10 mm a code, saturating at 10.23 m. The source's own step is finer (1.6 mm
  at 9 m). Stored in `property:depth:*`. No Rerun reader opens the FFV1 MKV (`Mp4Reader`: "MP4 demux: ftyp not
  found"), so PyAV decodes the gray16le frames and a 65,536-entry table maps pixel to code before the shared AV1
  encoder; the HDF5 sidecar and the masks go through `Hdf5Reader`.
- `masks` (`form_hoi_masks`): the human and object masks, full resolution, lossless.
- `floor`: one floor, the solid quad on the shipped plane at `/world/gt/floor`, derived from the base layer (its
  `/world/gt/ground_plane:plane` and camera transforms), not from the raw: convert writes it after base, and
  `pixi run -e dataforge --frozen python tools/apps/form_hoi_floor.py [--dataset.sequences ...] [--force]` writes it for
  converted segments whose raw is gone (`DATAFORGE_OUTPUT_ROOT` = the tier's tree; register the new files with
  `dataforge-register --replace`; the tool has no pixi task). The quad faces the cameras whatever the sign of the shipped plane. The grid stays in
  every base written before 2026-12-12 (smoke's older base versions and all of small's base); the layouts hide it.
- `object_pose`, `object_mesh`: the object at `/world/gt/objects/<object_id>`.
- `mhr` (`dataforge-convert`, CPU): `/world/gt/body/mhr/params`, the release's MHR parameters only (`mhr_params_mv.pt`:
  identity once, then per frame `model_params`, `global_rot`, `body_pose`, `hand_pose`, `scale`, `cam_t`), as shipped.
  No mesh and no keypoints.
- `soma` (`dataforge-form-hoi-body`, GPU environment `dataforge-soma-x`): `/world/gt/body/soma`, SOMA posed at detail
  `xlo` (612 vertices, 1,220 faces): mesh, 77 joints and the release's SOMA parameters.
- Why: Pablo's decision of 2026-12-12, for easy viewing and download. The release's posed MHR mesh was half of every
  episode's bytes (224 KB a frame) and SOMA `low` 6x the bytes of `xlo`; one body mesh is enough to see the person, and
  the MHR parameters keep the release's own fit. The shipped MHR mesh stays in the raw `mhr_mesh_mv.pt`.
- `dataforge-form-hoi-check` (same environment) measures the release, not the conversion, and writes nothing: SOMA
  (posed at `--soma-lod`, default `xlo` as in the layer) against the MHR mesh it reads from the raw `mhr_mesh_mv.pt`
  (joints, surface), and both against each view's human mask (IoU, boundary px) and depth (signed residual by camera
  distance), on every 10th frame, about 60 s for a 1,071-frame episode.
- Body level of detail (per frame; the release ships MHR at lod1):

  | Model / level | vertices | KB per frame |
  | --- | --- | --- |
  | **SOMA xlo (default)** | 612 | 9.3 |
  | SOMA low | 4,505 | 56.7 |
  | SOMA mid | 18,056 | 220.6 |
  | MHR lod1 (as shipped, not logged) | 18,439 | 225.4 |
  | **MHR parameters only (default)** | — | 1.4 |

  The MHR lod1 forward reproduces the release's `mhr_mesh_mv.pt` to 0.002 mm. Both models output Y-up; the world is
  `diag(1, -1, -1)` of the model frame (and cm to m for MHR), nothing else. SOMA and MHR surfaces agree to a median of 3-6 mm.
- Blueprints: default = the world framed from above the front camera with the SOMA body, the object, the floor and the
  frusta; below it a tab row of the four colour views: `Colour + SOMA`, `Colour + masks` and `Depth` (2D). MHR is
  logged as parameters only, so no view draws it. Named: `soma only` (body, object and floor with no depth cloud: the cheap
  view that decodes no depth) and `depth cloud` (the four depth clouds in 3D, the eye inside the room). The default draws the front camera's cloud only: four clouds cost 2.3x the frame time (17.6 against 41 fps on
  the 5090). The table card shows the world with the SOMA body beside the front view.

Measured depth agreement (`reports/W1-DEPTH-CHECKS.md` of the port):

| Check | front | back | left | right |
| --- | --- | --- | --- | --- |
| floor plane, median abs mm (hook, frame 0) | 2.7 | 11.5 | 5.2 | 46.7 |
| object mesh at its pose, median mm (hook / trash can) | 5.9 / 12.6 | 8.5 / 9.1 | 8.7 / 27.6 | 9.4 / 6.7 |
| body mesh, signed median mm (SOMA, hook) | -9.5 | -3.0 | -3.8 | -3.3 |
| static background vs the other three clouds, along the ray, mm | — | +3 to +19 | 0 to -3 | -9 to -13 |

The right camera's background sits about 3 cm from the other three clouds (median nearest-point 28-34 mm against
12-15 mm for the other pairs), with a flat -11 mm along the ray over 1.5-9 m and over the image radius, while the
person and the object agree in that camera. Cause open; not corrected.

### Body alignment on ten small segments

`dataforge-form-hoi-check --sequences ...` (environment `dataforge-soma-x`, stride 10) on ten small segments with
different objects and persons; it reads the raw and writes nothing.
Measured with SOMA at `low`, before the `xlo` default (next section).

| segment | object | person | frames measured | SOMA-MHR joints median mm | SOMA-MHR surface median / p95 mm | mask IoU (mean of 4 views) SOMA / MHR | depth signed median mm SOMA front/back/left/right | MHR |
|---|---|---|---|---|---|---|---|---|
| 2026-03-13_10-50-36_woven_basket_pick_place_ground_03 | woven_basket | 003 | 45 | 16.5 | 5.0 / 22.9 | 0.778 / 0.798 | -9.5/-4.6/-6.4/+6.9 | -6.8/-2.6/-3.9/+5.6 |
| 2026-03-31_14-27-09_wet_floor_sign_walk_around_04 | wet_floor_sign | 001 | 94 | 8.7 | 3.5 / 11.4 | 0.772 / 0.774 | -17.3/-9.6/-9.2/-7.1 | -15.5/-7.5/-6.9/-4.8 |
| 2026-04-02_15-25-24_g1_box_push_no_feet_03 | big_black_box | 002 | 83 | 25.7 | 7.4 / 22.3 | 0.692 / 0.714 | -16.1/+9.6/-7.0/-9.0 | -15.1/+9.6/-3.3/-6.7 |
| 2026-04-13_18-29-40_toy_car_rotate_air_04 | toy_car | 011 | 89 | 10.7 | 5.2 / 15.8 | 0.776 / 0.789 | -19.1/-13.4/-12.6/-13.1 | -15.6/-10.6/-9.8/-9.9 |
| 2026-04-15_18-21-40_big_fish_hook_drag_04 | big_fish_hook | 012 | 73 | 8.4 | 3.3 / 23.5 | 0.807 / 0.825 | -8.6/-5.4/+4.5/-2.8 | -7.6/-2.2/+3.1/+0.6 |
| 2026-04-25_15-51-16_giant_cardboard_box_rotate_midair_06 | giant_cardboard_box | 016 | 86 | 6.9 | 3.8 / 17.9 | 0.686 / 0.690 | -11.4/+12.0/+4.3/+6.4 | -7.3/+6.9/+4.5/+4.6 |
| 2026-05-21_10-03-17_luggage_pick_place_push_01 | luggage | 008 | 54 | 6.7 | 3.1 / 12.1 | 0.784 / 0.793 | -6.7/-2.0/+6.6/+5.1 | -4.2/+2.3/+5.6/+5.3 |
| 2026-05-28_17-23-20_ceramic_vase_slide_02 | ceramic_vase | 020 | 79 | 15.3 | 5.5 / 15.4 | 0.796 / 0.801 | -13.6/+2.0/-4.2/+3.1 | -10.4/+2.7/-1.9/+2.3 |
| 2026-06-03_16-53-03_skinny_wood_chair_rest_feet_04 | skinny_wood_chair | 021 | 30 | 5.0 | 3.6 / 20.9 | 0.792 / 0.804 | +3.0/-5.4/+3.5/+5.6 | -2.4/-2.5/+4.7/+4.7 |
| 2026-06-05_09-31-12_microwave_away_03 | microwave | 022 | 36 | 12.9 | 4.4 / 14.1 | 0.804 / 0.808 | -18.6/+4.5/+4.0/-3.2 | -16.1/+2.7/+2.9/+2.6 |

### Body alignment at xlo, smoke segments

The same check on the two smoke segments, SOMA at `xlo` (the layer) against `low` (the earlier default); MHR is the
shipped mesh, read from the raw (trash can: its 105 frames without the failure flag). Mask IoU is the mean of the four
views, boundary px the median of the four view medians, depth the signed median per view (front/back/left/right; + =
depth behind the mesh). "exact" is the symmetric point-to-triangle distance (trimesh, every 10th frame); the check's own
number uses surface samples, which overstate it on the coarse `xlo` triangles.

| segment | SOMA | surface median / p95 mm (check) | surface median / p95 mm (exact) | mask IoU | boundary px | depth signed median mm |
|---|---|---|---|---|---|---|
| big_fish_hook_rotate_01 | xlo | 14.8 / 71.5 | 10.6 / 70.4 | 0.740 | 8.4 | -17.2/-10.1/-11.9/-13.2 |
| big_fish_hook_rotate_01 | low | 3.3 / 10.5 | 2.4 / 9.4 | 0.840 | 5.2 | -7.9/+3.7/+3.9/-4.4 |
| big_fish_hook_rotate_01 | MHR | — | — | 0.842 | 5.4 | -5.2/+3.7/+3.3/-1.2 |
| blue_trash_can_drag_003 | xlo | 18.3 / 79.3 | 14.4 / 78.3 | 0.680 | 9.8 | -17.0/-10.2/-11.6/-12.1 |
| blue_trash_can_drag_003 | low | 5.9 / 22.9 | 4.8 / 23.3 | 0.774 | 7.5 | -9.5/-3.3/-4.0/-3.9 |
| blue_trash_can_drag_003 | MHR | — | — | 0.794 | 6.8 | -7.8/+1.5/-1.9/-2.6 |

`xlo` is a coarse proxy, not the body surface: its vertices sit a median 22-29 mm off the MHR surface (2-5 mm at `low`),
its silhouette covers about 0.1 less IoU, and its surface lies 7-16 mm further behind the depth than `low` in every view. Joints do not
change with the level of detail (SOMA-MHR joints median 7.6 and 21.1 mm). For measurements against the video or the
depth, pose SOMA at `low` or use the MHR mesh from the raw (`dataforge-form-hoi-check --soma-lod low`).

## Differences from simplecv

None: simplecv has no FORM-HOI reader.

## Parity with simplecv

Not applicable.

## Timing

Smoke on pablo-dl-server (RTX 5090), December 2026: base 2.4 s and 7.2 s per segment (5.4 s and 35.7 s of capture),
depth + masks 57 s for both, body step (`soma`, xlo) about 2 s for the 1,071-frame segment (peak GPU 519 MB). The
parameters-only `mhr` layer: 1.5 MB, written in 0.04 s for the 1,071 frames (the mesh layout took 20 s and 1.3 GB RSS).
`final_per_raw` = 0.12, measured on the small tier with this layout (312.4 GB of tars -> 36.4 GB of layers; smoke:
0.14). The earlier mesh layout measured 0.32 (1.716 GB of tars -> 0.555 GB of layers; mhr was half of it); with this
layout the two body layers of the 1,071-frame segment are 11.5 MB instead of 300 MB.

## Known gaps

- The right camera's 3 cm background disagreement (above).
- `output_symmetry.json`, `interaction_trim.json` and the QA metrics are not logged.
- The right cameras of the stereo pairs are not in the release.
- Provenance text: each body layer's static `params` names the FORM-HOI release (`source_repo`, `source_revision`) and
  its own `frame_convention`; only `soma` names SOMA-X (`assets_repo`, `assets_revision`), the model that posed it.
  `mhr` and `soma` layers written before this layout (smoke and small, until rewritten) still say "MHR output / 100
  (cm)" and SOMA-X on `mhr`.
