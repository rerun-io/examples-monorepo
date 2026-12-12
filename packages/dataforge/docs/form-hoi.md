# FORM-HOI

![FORM-HOI: the four camera frustums, the floor and the SOMA and MHR bodies in 3D, and the four colour views with both bodies over the person](media/datasets/form-hoi.webp)

*`form-hoi__2026-04-07_13-27-49_big_fish_hook_rotate_01` at 3 s: the world with the four frustums, the floor grid,
both body models (SOMA orange, MHR blue) and the hook (top); the four colour views with SOMA over the person (bottom).*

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
| ✅ | `ground_plane.json` | static | `base` | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `LineStrips3D` | `/world/gt/ground_plane` (grid on the plane; coefficients beside it) |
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
  undistorted), colour video, floor grid, failure flag, properties.
- `depth` (`form_hoi_depth`): a half-resolution pinhole `cam_01` (768x576) under each rig and its `DepthVideoStream`,
  coloured by `cam_00`'s video. Decode `depth_m = 65535 / pixel - 1` (pixel 0 = no depth), from the public pipeline code
  (`github.com/AlexWUrobot/v2d-track1`, `reconstruction/modules/v2d_common/datatypes.py`, `DepthImage`, commit
  04fba1fa); it has no free parameter. 10 mm a code, saturating at 10.23 m. The source's own step is finer (1.6 mm
  at 9 m). Stored in `property:depth:*`. No Rerun reader opens the FFV1 MKV (`Mp4Reader`: "MP4 demux: ftyp not
  found"), so PyAV decodes the gray16le frames and a 65,536-entry table maps pixel to code before the shared AV1
  encoder; the HDF5 sidecar and the masks go through `Hdf5Reader`.
- `masks` (`form_hoi_masks`): the human and object masks, full resolution, lossless.
- `object_pose`, `object_mesh`: the object at `/world/gt/objects/<object_id>`.
- `mhr` (`dataforge-convert`, CPU): `/world/gt/body/mhr`, the release's posed lod1 mesh, keypoints and parameters.
- `soma` (`dataforge-form-hoi-body`, GPU environment `dataforge-soma-x`): `/world/gt/body/soma`.
- `dataforge-form-hoi-check` (same environment) measures the release, not the conversion, and writes nothing: SOMA
  against the shipped MHR mesh (joints, surface), and both against each view's human mask (IoU, boundary px) and depth
  (signed residual by camera distance), on every 10th frame, about 60 s for a 1,071-frame episode.
- Body level of detail (per frame; the release ships MHR at lod1):

  | Model / level | vertices | KB per frame |
  | --- | --- | --- |
  | SOMA xlo | 612 | 9.7 |
  | **SOMA low (default)** | 4,505 | 56.7 |
  | SOMA mid | 18,056 | 220.6 |
  | **MHR lod1 (as shipped)** | 18,439 | 225.4 |

  The MHR lod1 forward reproduces the release's `mhr_mesh_mv.pt` to 0.002 mm. Both models output Y-up; the world is
  `diag(1, -1, -1)` of the model frame (and cm to m for MHR), nothing else. SOMA and MHR surfaces agree to a median of 3-6 mm.
- Blueprints: default = the world framed from above the front camera with both bodies, the object, the floor and the
  frusta; below it a tab row of the four colour views: `Colour + SOMA`, `Colour + MHR`, `Colour + both`,
  `Colour + masks` (no bodies) and `Depth` (2D). Named: `soma only`, `mhr only`, and `depth cloud` (the same with the
  four depth clouds in 3D). The default leaves the clouds out: four clouds cost 2.3x the frame time (17.6 against
  41 fps on the 5090). The table card shows the world beside the front view.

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

## Differences from simplecv

None: simplecv has no FORM-HOI reader.

## Parity with simplecv

Not applicable.

## Timing

Smoke on pablo-dl-server (RTX 5090), December 2026: base 2.4 s and 7.2 s per segment (5.4 s and 35.7 s of capture),
depth + masks 57 s for both, body step (`soma`) about 3 s for the 1,071-frame segment; the `mhr` layer in convert: 20 s and 1.3 GB RSS for the 1,071 frames on the CPU (whole process, host at load 66).
`final_per_raw` = 0.32 (1.716 GB of tars -> 0.555 GB of layers; mhr is half of it).

## Known gaps

- The right camera's 3 cm background disagreement (above).
- `output_symmetry.json`, `interaction_trim.json` and the QA metrics are not logged.
- The right cameras of the stereo pairs are not in the release.
