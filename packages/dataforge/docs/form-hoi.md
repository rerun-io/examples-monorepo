# FORM-HOI

![FORM-HOI](media/datasets/form-hoi.webp)

- **Source**: [nvidia/form-hoi](https://huggingface.co/datasets/nvidia/form-hoi) (CC-BY-4.0, pinned `46e25c0583db24d3d95e01a126170e8032f84bf5`, `HF_TOKEN` required). 4 static Hawk left cameras (`rig_00..03/cam_00`: front/back/left/right, 1536x1152, 30 Hz), 4,135 episodes (4.5 TB), 61 objects, 22 persons. Catalog `dataforge.<tier>.form-hoi` (`-smoke`, `-small`).
- **Smoke**: `2026-04-07_13-27-49_big_fish_hook_rotate_01` (163 f) and `2026-02-20_17-04-41_blue_trash_can_drag_003` (1,071 f, 4 failure segments).
- **Clocks & GPU step**: 30 Hz frame index (`i / 30 s`, depth `.h5` `frame_pts` verified <= 1 ms). `soma` reads raw (`gpu_reads_raw`), so `dataforge-tier` holds raw until `dataforge-form-hoi-body` succeeds and verifies completeness (`final_per_raw = 0.12`).
- **Measured (RTX 5090, smoke)**: depth median mm (front/back/left/right) floor 2.7/11.5/5.2/46.7, hook 5.9/8.5/8.7/9.4, SOMA -9.5/-3.0/-3.8/-3.3. `dataforge-form-hoi-check` stride 10: SOMA `xlo` (9.3 KB/f) surface 10.6/14.4 mm, IoU 0.740/0.680; `low` (56.7 KB/f) 2.4/4.8 mm, IoU 0.840/0.774; MHR `lod1` IoU 0.842/0.794. Base 2.4/7.2 s, depth+masks 57 s, `soma` `xlo` ~2 s (519 MB peak GPU).

## Raw inventory

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `videos/<view>_stereo_camera_left.mp4` | 30 Hz | `base` | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` | `/world/rig_NN/cam_00/pinhole/video`, H.264 re-encoded with 60-frame GOPs |
| ✅ | `edex` | static | `base` | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Pinhole`, `Transform3D` | `/world/rig_NN/cam_00`; the four right cameras of the stereo pairs are not released |
| ✅ | `depth/<view>_stereo_camera_left.ffv1.<sha256>.mkv` | 30 Hz | `depth` | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `DepthVideoStream` | `/world/rig_NN/cam_01/pinhole/depth`, 10-bit AV1 at 10 mm a code |
| ❌ | `depth/<view>_stereo_camera_left.h5` | static | — | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> *`AnyValues`* | encoding sidecar; its frame count and `frame_pts` are checked against the video, not logged |
| ✅ | `human_masks/<view>_stereo_camera_left.h5` | 30 Hz | `masks` | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `EncodedSegmentationImage` | `/world/rig_NN/cam_00/pinhole/segmentation`, class 1 of one 8-bit greyscale PNG of class ids at the full 1536x1152 |
| ✅ | `object_masks/<view>_stereo_camera_left.h5` | 30 Hz | `masks` | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `EncodedSegmentationImage` | `/world/rig_NN/cam_00/pinhole/segmentation`, class 2 (wins where both masks are set); the `AnnotationContext` there names and colours the classes |
| ✅ | `poses.npy` | 30 Hz | `object_pose` | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `/world/gt/objects/<object_id>`; rows `pose_valid_mask.npy` rejects are not drawn |
| ✅ | `pose_valid_mask.npy` | 30 Hz | `object_pose` | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` | `/world/gt/objects/<object_id>/confidence` (1 valid, 0 invalid) |
| ✅ | `object_mesh/output_aligned.glb` | static | `object_mesh` | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Asset3D` | `/world/gt/objects/<object_id>/mesh` |
| ❌ | `object_mesh/output_symmetry.json` | static | — | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> *`AnyValues`* | no consumer yet |
| ✅ | `ground_plane.json` | static | `floor` | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Mesh3D` | `/world/gt/floor` (a solid quad on the plane, under the rig); the coefficients and the feet-to-plane median stay on `/world/gt/ground_plane` in `base` |
| ✅ | `failure_segments.json` | intervals | `base` | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` | `/world/gt/quality/failure` (1.0 inside an interval); the intervals beside it ⚠️ untyped |
| ✅ | `hoi_metadata.yaml` | static | `base` | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | recording properties `episode` and `capture` |
| ✅ | `soma_params.npz` | 30 Hz | `soma` | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Mesh3D`, `Points3D` | `/world/gt/body/soma/{mesh,joints,params}` (SOMA-X forward) |
| ✅ | `mhr_params_mv.pt` | 30 Hz | `mhr` | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` | `/world/gt/body/mhr/params` (shipped MHR parameters only; no mesh or keypoints) |
| ❌ | `mhr_mesh_mv.pt` | 30 Hz | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Mesh3D`* | retained in raw only (used by `dataforge-form-hoi-check`; reproducible from `mhr_params_mv.pt` to 0.002 mm) |
| ❌ | `interaction_trim.json` | static | — | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> *`AnyValues`* | trim decision; the release is already trimmed |
| ❌ | `tiled_hoi_overlay.mp4` | 30 Hz | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`VideoStream`* | upstream render of the four views |
| ❌ | `metrics/**` and `revalidation/**`: `accuracy/check_accuracy.json`, `chamfer/{human,object}.json`, `silhouette/{human,object}.json`, `object_mask/check_object_mask.json` | static | — | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> *`AnyValues`* | upstream QA outputs; their result is `failure_segments.json` |
| ❌ | `failure_segments/{export,human_source,metric_source,source}_failure_segments.json`, `interaction_trim/interaction_trim.json` | static | — | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> *`AnyValues`* | copies and inputs of `failure_segments.json` and `interaction_trim.json` |
| ❌ | `*/manifest.json`, `checkpoint/manifest.json`, `task_manifests/face_detector_manifest.json`, `label_validation/sha*` | static | — | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> *`AnyValues`* | provenance of the upstream pipeline runs |
| ❌ | `previews/<view>_stereo_camera_left_bbox.png` | static | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`EncodedImage`* | upstream QA renders |
| ❌ | `object_mesh/output.usd`, `object_mesh/visual_asset.usd`, `textures/output_aligned_texture*.png` | static | — | <img src="media/icons/view_3d.svg" width="14" alt="3D"> *`Asset3D`* | the same object as `output_aligned.glb`, in USD; the GLB already embeds its texture |

**Archetype check:** failure intervals beside `/world/gt/quality/failure` are untyped `AnyValues`; everything else uses a typed archetype.
