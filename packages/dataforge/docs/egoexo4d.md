# Ego-Exo4D with Ego-Exo4D-HM

![Ego-Exo4D: the SMPL-H body among the GoPros, the Aria cameras and the GoPro views](media/datasets/egoexo4d.webp)

*`egoexo4d__cmu_bike02_4` at mid-sequence: the SMPL-H body and the GoPro frustums in 3D (left); the Aria RGB, SLAM and
eye cameras (right); the GoPros with the projected body (bottom; GoPro 5 has no frame at this time).*

## Source

- Takes: Ego-Exo4D v2 (https://ego-exo4d-data.org), the public S3 release `s3://ego4d-consortium-sharing/egoexo-public/v2`
  that the official `egoexo` CLI reads. Access is gated: sign the Ego-Exo4D agreement (https://ego4ddataset.com); about two days
  later AWS keys arrive by email. **The keys expire 14 days after issue**; requesting access again renews them.
- Fits: Ego-Exo4D-HM (https://abhiram824.github.io/egoexo4d_human_meshes/, arXiv 2609.30187), the Hugging Face dataset
  `Ego-Exo4D-HM/npz-datasets` at `6e1cd862`, not gated. 2,649 takes, one npz per take, SMPL-H fits of the camera wearer
  made with SLAHMR from four exo GoPros (ViTPose body + HaMeR hand keypoints, triangulated). Only these takes are converted.
- Body models: `pablovela5620/mamma-streaming-data` at `0a961eed` (private): `body_models/smplh/SMPLH_MALE.npz` (the AMASS
  "extended SMPL+H" male model, 16 betas, the file SLAHMR ships) and `body_models/smplx/SMPLX_NEUTRAL.npz` (only its MANO hand
  PCA basis is read).
- Catalog `dataforge.<tier>.egoexo4d`, sample `dataforge.full.egoexo4d-sample`. Identity: `egoexo4d__<take_name>`.
- Rig 0 is the wearer's Aria; rigs 1..N are the localized GoPros in `gopro_calibs.csv` order (HM's view order).
- `property:episode:{take_uid,activity,task,university,capture}` from `takes.json`; `property:capture:clock_source`,
  `clock_filled_frames` (frames whose timesync stamp was missing), `source_resolution`, `image_rotation_cw_deg` (90, the Aria
  MP4s) and `trajectory_coverage` (share of frames with a pose).
- Camera-source metadata: GoPros `source_width/height` 3840×2160 (2160×3840 portrait), `stored_width/height` 1920×1080;
  Aria streams carry `stream_id` (`214-1`, `1201-1`, `1201-2`, `211-1`). Everything is re-encoded (`cq` 36, `gop` 60).

## Get the raw data

### Access

Manual; the keys arrive about two days after the request and expire 14 days after issue.

1. Open <https://ego4ddataset.com>, sign the Ego-Exo4D agreement and request access.
2. Wait for the email with an AWS access key id and secret key.
3. Store them as AWS profile `egoexo4d`: `aws configure --profile egoexo4d` (region `us-east-1`); they live in
   `~/.aws/credentials` on that machine only.
4. Check: `aws s3 ls --profile egoexo4d s3://ego4d-consortium-sharing/egoexo-public/v2/metadata/` lists files.
5. Renew after 14 days: request access again (step 1).


Store the keys as AWS profile `egoexo4d` with `aws configure --profile egoexo4d` (machine-local `~/.aws/credentials`; or pass
`--aws-profile`), then:

```bash
pixi run -e dataforge dataforge-download egoexo4d --sequences cmu_bike02_4   # models, takes.json/captures.json, one fit
pixi run -e dataforge dataforge-download egoexo4d                            # every fit (~48.5 GB)
pixi run -e dataforge dataforge-download --list-remote egoexo4d              # JSON lines: take, bytes, take files (after a download: reads takes.json)
pixi run -e dataforge dataforge-convert egoexo4d --sequences cmu_bike02_4
```

- `download` fetches the shared files only: the two body models (pinned, sha256-verified), the release `metadata` part
  (`takes.json`, `captures.json`) and the selected fits into `<root>/hm/<take>/`.
- `convert` fetches each take's files from the release manifests, exactly what base reads: first `closed_loop_trajectory.csv`
  and `gopro_calibs.csv` (`take_trajectory`), which name the localized GoPros; then the frame-aligned videos of those GoPros and
  of the Aria's four streams (`takes`), the image-less VRS for the Aria calibration (`take_vrs_noimagestream`, path from its
  manifest), and the capture's `timesync.csv` (`captures`). A take without a localized GoPro is refused before its videos.
  `prefetch` fetches the next take while one converts. A file lands under `<root>/.dataforge-staging` and is renamed into place
  only at the manifest's size.
- Once the take converts cleanly its take files are deleted (`raw_files`; `--keep-raw` keeps them). The fits, models, metadata and base's
  sidecars stay, so the derived layers rebuild without the release; `timesync.csv` stays because other takes of the capture share it.
- Default raw root `$DATAFORGE_RAW_ROOT/egoexo4d`; `--model-root` moves the body models.

## Raw inventory

Release paths are as the official `egoexo` CLI writes them under the raw root; HM paths are files of the HM dataset, then the npz
keys after the file name.

| | Shipped file or stream | Rate | Layer | Archetype | Logged as, or why not |
| --- | --- | --- | --- | --- | --- |
| ✅ | `takes/<take>/frame_aligned_videos/cam<NN>.mp4` (`gp<NN>` at UPenn; the capture's non-ego cameras, quality-1 GoPros) | 30 Hz frame-aligned | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` | `/world/rig_NN/cam_00/pinhole/video`, 1080p AV1 |
| ❌ | Same, GoPros with `quality != 1` | 30 Hz | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`VideoStream`* | Ego-Exo4D could not localize them (no pose) |
| ✅ | `frame_aligned_videos/<aria>_214-1.mp4` (RGB) | 30 Hz | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` | `/world/rig_00/cam_00/pinhole/video` |
| ✅ | `frame_aligned_videos/<aria>_1201-1.mp4`, `frame_aligned_videos/<aria>_1201-2.mp4` (SLAM) | 30 Hz | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` | `/world/rig_00/cam_01`, `cam_02`; about one take in seven (IIITH, NUS, Uniandes, UPenn) ships them 640x480, the upright image resized to the readout's shape: base stores them 480x640 again (`stored_width/height`) |
| ✅ | `frame_aligned_videos/<aria>_211-1.mp4` (both eye cameras in one frame) | 10 Hz images in a 30 Hz video: two frames of three are black padding | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `VideoStream` | `/world/rig_00/cam_03/pinhole/video`, the real images only, at their own times; black where an image belongs means the eye camera started late, stopped early or dropped samples (seen: 1 to 8 in a row), and the viewer holds the last image; an image off the one-in-three phase refuses the take, and so does a take with no image at all (a preview that ends before the first image logs the camera without video); video only: no single calibration describes the paired image |
| ✅ | `takes/<take>/trajectory/gopro_calibs.csv` | static | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `PinholeWithDistortion` (custom) · <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | GoPro `world_T_cam` and KB4 lens on `/world/rig_NN/cam_00` |
| ✅ | `takes/<take>/trajectory/closed_loop_trajectory.csv` | ~1 kHz device clock | base | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Transform3D` | `/world/rig_00` `world_T_device` at each frame, interpolated inside ≤ 2 ms brackets by the shared MPS reader (`aria.read_trajectory`), else NaN |
| ❌ | Other `trajectory/` files, semidense points, eye gaze, audio, the full VRS, annotations and the other release parts | — | — | — | Outside this port (the ego_pose GT layer was declined) |
| ✅ | `<aria>_noimagestreams.vrs` tag `calib_json` | static | base | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `PinholeWithDistortion` (custom) | Aria camera calibrations (FISHEYE624, thin-prism omitted), quarter-turned to the MP4 orientation, on `/world/rig_00/cam_00..02` |
| ✅ | `captures/<capture>/timesync.csv` `<aria>_214-1_capture_timestamp_ns` | per frame | all | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `video_time` (timeline) | The `video_time` index of every layer; a missing stamp repeats the last one (`clock_filled_frames`) |
| ✅ | `metadata`: `takes.json`, `captures.json` | static | base | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` (properties) | `property:episode:{take_uid,activity,task,university,capture}`; the take's video list and capture name |
| ✅ | `hm/<take>/points_triangulated_world_results_merged.npz: {trans,root_orient,pose_body,hand_pose,betas_per_frame}.npy` | 30 Hz | body_pose | <img src="media/icons/view_dataframe.svg" width="14" alt="data"> `AnyValues` ⚠️ untyped | `/world/gt/body/smplh`, raw, every frame |
| ✅ | Same npz: `valid.npy` | 30 Hz | body_pose | <img src="media/icons/view_timeseries.svg" width="14" alt="time series"> `Scalars` | `/world/gt/body/smplh/valid` |
| ✅ | Same npz: `joints3d.npy` (OpenPose 25 + 2×21 hands) | 30 Hz | body_pose | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Points3DWithConfidence` (custom) | `/world/gt/coco133_xyz`; confidence 1.0, invalid frames NaN with confidence 0 |
| ✅ | HM parameters + SMPL-H male | 10 Hz, plus every frame where `valid` changes | body_mesh | <img src="media/icons/view_3d.svg" width="14" alt="3D"> `Mesh3D` | `/world/gt/body/mesh`; invalid frames are empty rows |
| ✅ | `coco133_xyz` through each GoPro's KB4 lens and each Aria camera's FISHEYE624 | 30 Hz | projections | <img src="media/icons/view_2d.svg" width="14" alt="2D"> `Points2DWithConfidence` (custom) | `<pinhole>/coco133_uv_projected`; no measured 2D |
| ❌ | Same npz: `chunk_ranges.npy` | — | — | — | Read, not logged: shape changes at chunk borders, checked to tile the take |
| ❌ | Same npz: `latent_pose.npy` (VPoser) | 30 Hz | — | — | `pose_body` is its decoded form |
| ❌ | Same npz: `cam_R.npy`, `cam_t.npy`, `intrins.npy`, `cam_dist.npy`, `joints2d.npy` | — | — | <img src="media/icons/view_2d.svg" width="14" alt="2D"> *`Points2D`* | SLAHMR's undistorted pinhole views (balance 0.8), not the shipped videos |
| ❌ | HM `README.md` | static | — | — | The dataset card; the pinned revision is in the `/world/gt/body/smplh` `source` |

Key: ✅ logged, ⚠️ partly logged, ❌ shipped but not logged. The icon is the viewer view that shows the archetype;
*italics* name the archetype a ❌ row would use. "(custom)" marks a simplecv archetype; all others are built into Rerun.

**Archetype check:** the SMPL-H parameters (`trans`, `root_orient`, `pose_body`, `hand_pose`, `betas_per_frame`) are untyped
`AnyValues`; they need a typed body-model archetype with named fields. Every other row uses a matching typed archetype.

## Clocks

`video_time` is the Aria RGB capture time on the Aria device clock (ns), from `timesync.csv` rows
`timesync_start_idx .. timesync_end_idx - 1`; a missing stamp repeats the last one (counted in `clock_filled_frames`). Frame `i` of every frame-aligned video and of
the HM fit is row `timesync_start_idx + i`; `frame_index` is `i`. The trajectory's `tracking_timestamp_us` is the same device clock.

## Layers and entities

- **base**: the cameras and videos above, the Aria pose, capture and episode properties (`source_num_frames`: every source video must
  hold exactly the take's frame count, or base refuses before anything is published or deleted). Published with base (base
  first, or neither): one sidecar `<output_root>/sidecars/<recording_id>/take.npz` (`times_ns`, `world_T_device` per frame, and
  the camera record as JSON: GoPro rows, the Aria `calib_json`, stored Aria stream sizes). A base without its sidecar redoes the
  take (re-fetching it), and a new base rebuilds every derived layer. Otherwise a layer that exists is done, as in every
  dataset: a `--force` run that stops after base leaves the old derived layers, and a second `--force` rebuilds them.
- **body_pose**: raw SMPL-H parameters (`hand_pose` = 45 PCA coefficients per hand in SMPL-X's MANO basis, mean added), `valid`,
  and `coco133_xyz`: body 0–16 and feet 17–22 from BODY_25 (neck and mid-hip have no slot), hands 91–132, face empty. No shipped
  confidence, so 1.0; frames with `valid == 0` are NaN with confidence 0.
- **body_mesh**: SMPL-H male mesh every third frame (10 Hz display layer) plus every frame where `valid` changes (so an invalid
  stretch between stride frames still clears the mesh), from SLAHMR's model (shape basis padded to 300 columns so
  `smplx` keeps 16 betas; a model file with fewer than 16 shape bases is refused). Its regressed joints match the shipped `joints3d` to 1e-6 m (`test_smplh_reproduces_shipped_joints`).
- **projections**: `coco133_xyz` through each GoPro's KB4 lens (OpenCV fisheye; checked against `cv2.fisheye.projectPoints`) and
  each calibrated Aria camera's FISHEYE624, at `<pinhole>/coco133_uv_projected`. No measured 2D.
- Fisheye rule: every camera pane shows the video and the projections only; the mesh is in the 3D view.
- Default blueprint: the scene, the four Aria panes in a column, GoPros 1–5 along the bottom. Table card: the scene without video
  beside GoPro 1. Both 3D views are rooted at `/world` (gravity-aligned, z up) with an orbital eye the viewer fits to the scene, so
  a kitchen and a soccer pitch both frame. GoPro frustums are 5 % of the layout's radius (at least 0.1 m), so they keep one
  on-screen size.

## Differences from simplecv

None: simplecv has no Ego-Exo4D adapter.

## Parity with simplecv

No simplecv reference. Parity is held against the release itself: the SMPL-H joints test above.

## Timing

Full run (2026-10-08/09, RTX 5090, prod env, batches of 40, rrds shipped to the NAS while the next batch converts): 2,649 takes,
104.6 h of capture in 18.2 h of conversion, 5.7× real time (median take 5.8×), including 2.2 h waiting on downloads. Download
speed depends on the lab's bucket: about 10 MB/s for UNC and Uniandes, up to 180 MB/s elsewhere; 4.97 TB raw in total, about
1.2 TB of rrds.

## Known gaps

Settled on the full run:

- Timesync rows `timesync_start_idx`..`timesync_end_idx - 1` give every take's frame count, and every MP4 holds exactly that many
  frames (base refuses otherwise; no take failed on it). The HM fit is one frame shorter in 2,640 takes and 3–6 frames shorter
  in 7; base and the layers keep the fit's length.
- The Aria MP4s are a quarter turn from the readout; RGB is 1408×1408, SLAM 480×640 (or 640×480 stretched, restored), the eye
  video 640×240 and not turned.

Kept as converted: the SLAM camera nodes' `source_width/height` give the release MP4's size (480×640, after the quarter turn), not
the readout's 640×480 that the shared key defines (before any rotation). Changing it means converting the 2,649 takes again, so
base keeps it and the corpus stays consistent; `image_rotation_cw_deg` (90) on the node states the turn.

Still open: the GoPro overlay was not compared with HM's own render (`scripts/run_mesh_vis_hands_egoexo.py`); the golden test
checks the camera nodes base logs against the fit's cameras, and the KB4 projection against `joints2d`, instead.

Source faults kept as shipped: `unc_soccer_09-21-23_01_7`'s GoPro 1 is 7 m below the pitch, looking up (its pose in the HM fit is
the same).
