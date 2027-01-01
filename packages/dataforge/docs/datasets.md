# dataforge datasets

This page lists every dataset that dataforge converts: what its source ships, and what we log from it.
Each dataset doc has a full "Raw inventory". The inventory lists every shipped file or stream, also the ones we do not
log, with the reason and the Rerun archetype.

**Key:** ✅ logged · ⚠️ partly logged · ❌ shipped but not logged · — not in the source.
The last column counts the inventory rows that are logged in full or in part. `tools/dev/doc_inventory.py counts`
prints the counts, and `tests/test_doc_inventory.py` checks this table against the docs.

## Overview

| Dataset | Cameras | Depth | IMU | Device pose | Hands | Body | Objects | Text | Shipped streams logged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Aria Gen2 pilot](aria_gen2_pilot.md#raw-inventory) | ✅ RGB, 4 SLAM · ❌ eye | ❌ | ✅ 2 IMUs | ✅ MPS SLAM | ✅ MPS hand tracking | — | ❌ hand-object | ❌ diarization | 8 of 28 |
| [ARKitScenes](arkitscenes.md#raw-inventory) | ✅ wide, ultrawide (iPad Pro) | ✅ ARKit depth (AV1 video), confidence | ✅ | ✅ ARKit | — | — | ✅ 3D boxes, ARKit mesh | — | 16 of 20 |
| [Assembly101](assembly101.md#raw-inventory) | ✅ 8 exo, 4 ego | — | — | ✅ ego extrinsics | ✅ 3D and 2D keypoints | — | — | ✅ fine and coarse actions | 11 of 23 |
| [AssemblyHands-X](assemblyhands-x.md#raw-inventory) | — (Assembly101's) | — | — | — | ✅ in SMPL-X | ✅ SMPL-X | — | — | 4 of 6 |
| [Ego-Exo4D](egoexo4d.md#raw-inventory) | ✅ GoPros, Aria RGB, SLAM, eye | — | ❌ in the VRS | ✅ Aria trajectory | ✅ SMPL-H hands | ✅ SMPL-H | — | ❌ annotations | 14 of 20 |
| [EPFL Smart Kitchen](epfl.md#raw-inventory) | ✅ 9 exo, HoloLens | ❌ | ❌ | ✅ HoloLens | ✅ MANO | ✅ SMPL | — | ✅ actions | 16 of 24 |
| [EuRoC MAV](euroc.md#raw-inventory) | ⚠️ stereo pairs only | — | ✅ | ✅ ground truth | — | — | — | — | 6 of 16 |
| [FORM-HOI](form-hoi.md#raw-inventory) | ✅ 4 static views | ✅ stereo depth (AV1 video) | — | — | ✅ SOMA (MHR params only) | ✅ SOMA (MHR params only) | ✅ 6-DoF pose, textured mesh, masks | ✅ task, quality flags | 13 of 23 |
| [Gen-HumanEgo](gen-humanego.md#raw-inventory) | ✅ 6 fisheye | ✅ one camera | ✅ | ✅ VIO | ✅ 21 joints, MANO | — | — | ✅ annotations | 16 of 25 |
| [Gen-HumanWholeBody](genrobot.md#raw-inventory) | ✅ 6 fisheye | — | ✅ | ✅ VIO | ✅ 21 joints, MANO | ⚠️ positions, no rotations | — | ✅ annotations | 14 of 18 |
| [GSI RoboCap-10k](gsi-robocap.md#raw-inventory) | ✅ 6 views | — | — | ✅ SLAM | ✅ 21 joints, MANO, SOMA-X mesh | — | — | ✅ captions | 16 of 21 |
| [Harmony4D](harmony4d.md#raw-inventory) | ✅ about 20 GoPros, Aria | — | — | ✅ Aria per frame | — | ✅ SMPL, COCO-17 | — | — | 11 of 16 |
| [Hilti × Trimble 2026](hilti-2026.md#raw-inventory) | ✅ 2 fisheye + 6 cube faces | — | ✅ 1 kHz | ✅ 30 Hz LiDAR-SLAM | — | — | — | — | 8 of 11 |
| [HO-Cap](hocap.md#raw-inventory) | ✅ 8 RealSense, HoloLens | ✅ RealSense depth (AV1 video) | — | ✅ HoloLens | ✅ MANO, 3D and 2D keypoints | — | ✅ 6-DoF pose, textured mesh, masks | ⚠️ task ID only | 16 of 19 |
| [HOT3D](hot3d.md#raw-inventory) | ✅ Aria or Quest 3 | — | ✅ Aria IMUs | ✅ headset | ✅ UmeTrack, MANO | — | ✅ 6-DoF pose, meshes | — | 17 of 28 |
| [Insta360](insta360.md#raw-inventory) | ✅ 2 fisheye lenses | — | ✅ | — | — | — | — | — | 9 of 17 |
| [LaMAria](lamaria.md#raw-inventory) | ✅ RGB, 2 SLAM | — | ✅ 2 IMUs | ✅ pseudo ground truth | — | — | — | — | 10 of 26 |
| [MAMMA](mamma.md#raw-inventory) | ✅ Vicon cameras or iPhones | — | — | — | ✅ in SMPL-X | ✅ SMPL-X, markers | — | ✅ keywords | 13 of 17 |
| [MammaSyn](mamma-syn.md#raw-inventory) | ✅ rendered cameras | — | — | — | ✅ in SMPL-X | ✅ SMPL-X, contacts | — | — | 12 of 19 |
| [Monado SLAM (MSD)](msd.md#raw-inventory) | ✅ 2 or 4 grey | — | ✅ IMU, magnetometer | ✅ ground truth | — | — | — | — | 6 of 21 |
| [RoboCap](robocap.md#raw-inventory) | ✅ 6 fisheye | — | ⚠️ 1 of 3 IMUs | — | — | — | — | — | 6 of 15 |
| [SelfCap](selfcap.md#raw-inventory) | ✅ 4 phones, OAK, Quest | — | ⚠️ OAK IMU | ⚠️ Quest head | ✅ Quest hands | ❌ Quest body | — | — | 12 of 18 |
| [SHOW3D](show3d.md#raw-inventory) | ✅ 8 rig, 2 headset | — | — | ✅ headset | ✅ UmeTrack | — | ✅ 6-DoF pose, meshes | ✅ captions | 20 of 27 |
| [TartanAir V2](tartanair.md#raw-inventory) | ✅ stereo pinhole, fisheye, equirect · ❌ cube faces | ❌ | ✅ | ✅ ground truth | — | — | — | — | 9 of 23 |
| [TUM-VI](tum-vi.md#raw-inventory) | ⚠️ stereo pairs, 8-bit | — | ✅ | ✅ motion capture | — | — | — | — | 5 of 11 |
| [UmeTrack](umetrack.md#raw-inventory) | ✅ 4 grey fisheye | — | — | ⚠️ headset | ✅ UmeTrack | — | — | — | 11 of 14 |
| [VSLAM-LAB](vslam-lab.md#raw-inventory) | ⚠️ listed frames | ⚠️ paired frames | ✅ where shipped | ✅ ground truth | — | — | — | — | 9 of 24 |
| [WildCap](wildcap.md#raw-inventory) | ✅ exo and ego videos | — | — | — | — | — | — | — | 3 of 5 |

The stills come from each dataset's catalog segment in the canonical viewer, with its default blueprint.

## Aria Gen2 pilot

![Aria Gen2 pilot: the glasses' cameras and hand keypoints in 3D, and the RGB and four SLAM views](media/datasets/aria_gen2_pilot.webp)

*`aria_gen2_pilot__clean_0` at mid-sequence: the glasses' camera frustums and the hand keypoints in 3D, following the
headset (left); the RGB and the four SLAM cameras (right).*

Meta's Aria Gen2 glasses, recorded with machine perception outputs.
**Logged:** the RGB and SLAM cameras, both IMUs, the factory calibration, the MPS trajectory and hand tracking.
**Not logged yet:** the eye cameras, depth, audio, the other sensors, and the extra MPS and annotation zips.
Inventory: [aria_gen2_pilot.md](aria_gen2_pilot.md#raw-inventory).

## ARKitScenes

![ARKitScenes: the ARKit mesh with the 3DOD boxes and the iPad's trail in 3D, beside the wide, ultrawide, depth and confidence views](media/datasets/arkitscenes.webp)

*`arkitscenes__48017950` at 30 s: the ARKit mesh, the 3DOD boxes and the iPad's path in 3D (left); wide, ultrawide,
ARKit depth and confidence (right); the IMU (bottom).*

Apple's iPad Pro room captures, turned upright by measured gravity.
**Logged:** the wide and ultrawide videos with per-frame intrinsics and lens distortion, the 60 Hz ARKit poses, the IMU,
the ARKit depth and confidence, the ARKit mesh and the 3DOD boxes.
**Not logged yet:** the frame dumps, the upsampling subset's high-res depth and the Faro laser scans (not downloaded).
Inventory: [arkitscenes.md](arkitscenes.md#raw-inventory).

## Assembly101

![Assembly101: camera frustums and hand keypoints in 3D, four ego views and eight exo views](media/datasets/assembly101.webp)

*`assembly101__nusar-2021_action_both_9022-b06c_9022_user_id_2021-02-23_112257` at 122 s: the camera frustums and both
hands' keypoints in 3D (top left), the current fine action (left), the four ego views (right), the eight exo views
(bottom).*

Toy assembly and disassembly, recorded by 8 exo and 4 ego cameras.
**Logged:** the 720p videos, calibration, ego camera poses, 3D and 2D hand keypoints, and the fine and coarse action labels.
**Not logged yet:** hand boxes, the official full-resolution videos, features, and the label splits.
Inventory: [assembly101.md](assembly101.md#raw-inventory).

## AssemblyHands-X

![AssemblyHands-X: the SMPL-X body and skeleton among the cameras, and the projected skeleton in the exo views](media/datasets/assemblyhands-x.webp)

*9012-c07c at 144.9 s in the viewer: the SMPL-X mesh and skeleton among the cameras (top left), the parent's ego views with its
own hands (right), the projected skeleton in the eight exo views (bottom).*

SMPL-X body and hand labels for 20 Assembly101 sequences: a sub-dataset that shows Assembly101's own videos, hands and actions.
**Logged:** the SMPL-X parameters as shipped, keypoints, mesh and exo projections, and our SOMA-X conversion.
**Not logged yet:** nothing of the labels; the ego views carry none, because they run on another clock.
Inventory: [assemblyhands-x.md](assemblyhands-x.md#raw-inventory).

## Ego-Exo4D

![Ego-Exo4D: the SMPL-H body among the GoPros, the Aria cameras and the GoPro views](media/datasets/egoexo4d.webp)

*`egoexo4d__cmu_bike02_4` at mid-sequence: the SMPL-H body and the GoPro frustums in 3D (left); the Aria RGB, SLAM and
eye cameras (right); the GoPros with the projected body (bottom; GoPro 5 has no frame at this time).*

Skilled activities, recorded by GoPros and an Aria wearer, with the Ego-Exo4D-HM body fits.
**Logged:** the localized GoPros, the Aria cameras and trajectory, SMPL-H parameters, keypoints and mesh.
**Not logged yet:** the GoPros that fail the quality flag, the Aria IMU, gaze, audio and the annotations.
Inventory: [egoexo4d.md](egoexo4d.md#raw-inventory).

## EPFL Smart Kitchen

![EPFL Smart Kitchen: the 3D kitchen with the SMPL body, the HoloLens view and nine exo views](media/datasets/epfl.webp)

*`epfl__train__YH2025__2023_06_09_09_17_42` at 633 s: the kitchen in 3D with the SMPL body and MANO hands (left), the
HoloLens view (right), the nine exo cameras (bottom).*

Cooking in a kitchen, recorded by 9 exo cameras and a HoloLens.
**Logged:** all videos, calibration, the HoloLens pose, the MANO hand and SMPL body parameters and keypoints (no meshes; TODO: SOMA at XLO), and the action labels.
**Not logged yet:** depth, the IMUs, the HoloLens eye and hand streams, and audio.
Inventory: [epfl.md](epfl.md#raw-inventory).

## EuRoC MAV

![EuRoC MAV: trajectory, stereo pair and IMU plots](media/datasets/euroc.webp)

*`euroc__MH_01_easy` at mid-sequence: the ground-truth path (top left), the rig that follows it (bottom left), the
stereo pair (right), gyroscope and accelerometer (bottom).*

A micro aerial vehicle in a machine hall and a Vicon room.
**Logged:** the stereo pairs, the IMU, calibration, and the ground truth.
**Not logged yet:** the raw Leica and Vicon measurements, the laser scan, and the frames without a stereo partner.
Inventory: [euroc.md](euroc.md#raw-inventory).

## FORM-HOI

![FORM-HOI](media/datasets/form-hoi.webp)

Four static Hawk stereo cameras, one person handling one object (NVIDIA, 4,135 episodes, 61 objects, 22 persons).
**Logged:** 4 colour views, calibration, 10-bit AV1 depth, human/object masks, object pose/mesh, floor quad, quality flags, SOMA body and MHR params. **Not logged:** symmetries, trim, shipped MHR mesh, QA metrics. Inventory: [form-hoi.md](form-hoi.md#raw-inventory).

## Gen-HumanEgo

![Gen-HumanEgo: six fisheye views, depth and hands](media/datasets/gen-humanego.webp)

*`gen-humanego__0003946848af465d9544e451b165fddc` at 87 s: the depth point cloud and the rig in 3D (top left), the task
and the action lanes (bottom left), camera2 with the hands and its depth (top right), the other five fisheye views.*

Egocentric human manipulation, recorded by the GenRobot DAS-Ego head rig with depth.
**Logged:** the six fisheye videos, depth, the IMU, the VIO pose, 21-joint hands with MANO, and the annotations.
**Not logged yet:** the depth previews, the relative pose, raw hand tracking, audio and the rig's URDF.
Inventory: [gen-humanego.md](gen-humanego.md#raw-inventory).

## Gen-HumanWholeBody

![Gen-HumanWholeBody: six fisheye views, the body and hands](media/datasets/genrobot.webp)

*`genrobot__000e6aac95f54aad8bdcd119606a8fde` at 90 s: the wearer's body, hands and head rig in 3D (top left), the task
and the action lanes (bottom left), the six fisheye views with the projected body and hands (right).*

Whole-body human motion, recorded by the GenRobot DAS-Ego rig with motion capture.
**Logged:** the six fisheye videos, the IMU, the VIO pose, hands with MANO, body joint positions, and the annotations.
**Not logged yet:** the body joint rotations, the relative pose, audio, and the resized camera info.
Inventory: [genrobot.md](genrobot.md#raw-inventory).

## GSI RoboCap-10k

![GSI RoboCap-10k: SOMA-X hands, the rig path, six views and the caption lanes](media/datasets/gsi-robocap.webp)

*`gsi-robocap__ep_017a6f1bd37d9bec5d0f88c2` at 19 s: the hands and the rig path in 3D (left), the caption lanes
(bottom left), the six views with the projected hands (right).*

GSI's public release of six-view egocentric episodes with hands and captions.
**Logged:** the six videos, the SLAM pose, hand keypoints and MANO, the SOMA-X hand mesh, captions and provenance.
**Not logged yet:** GSI's precomputed path and trail, and the side-camera calibration copy.
Inventory: [gsi-robocap.md](gsi-robocap.md#raw-inventory).

## Harmony4D

![Harmony4D: two SMPL bodies in the GoPro ring, both Aria views and eight GoPro views](media/datasets/harmony4d.webp)

*`harmony4d__test__01_hugging__002_hugging` at 7.5 s: the two SMPL bodies inside the ring of GoPro frustums (left); both
Aria RGB cameras (right); eight of the GoPros with the projected keypoints and boxes (bottom).*

Close human-human interaction, recorded by about 20 GoPros and Aria glasses.
**Logged:** all cameras, calibration, Aria poses, SMPL parameters and vertices, COCO-17 keypoints and boxes.
**Not logged yet:** the 2D poses, the COLMAP points and the authors' leftover files.
Inventory: [harmony4d.md](harmony4d.md#raw-inventory).

## Hilti × Trimble 2026

![Hilti × Trimble 2026: the rig path, upright dual fisheye lenses with static masks, and 1 kHz IMU plots](media/datasets/hilti-2026.webp)

*`hilti2026__floor_6_2025-06-18_run_1` at 22.3 s: the LiDAR-SLAM ground-truth path (top left), the rig following it
(bottom left), both 180°-rotated Insta360 fisheye lenses with static corner masks (right), and 1 kHz IMU plots
(bottom).*

Handheld Insta360 ONE RS 1-Inch 360 dual-fisheye captures across active construction floors (CC BY-NC-SA 3.0).
**Logged:** both upright AV1 fisheye streams, rotated KB4 calibration, rolling shutter, static lens masks, 1 kHz IMU
with Kalibr noise model and camera–IMU time offset, dense 30 Hz LiDAR-SLAM ground truth, and derived 6-face pinhole
cubemap (`cube`).
**Not logged yet:** floor plans (`floorplans/`), the four raw calibration bags, and ROS 2 bag `metadata.yaml` sidecars.
Inventory: [hilti-2026.md](hilti-2026.md#raw-inventory).

## HO-Cap

![HO-Cap: eight RealSense cameras and the HoloLens around a table, with MANO hands and the object meshes in 3D](media/datasets/hocap.webp)

*`hocap__subject_1__20231025_165502` at 12 s: the 3D world with the nine camera frustums, the right hand's MANO mesh and
the object meshes (top left); the HoloLens view (top right); the eight RealSense views (bottom).*

Hand-object interaction at a table, recorded by 8 RealSense cameras and a HoloLens.
**Logged:** RGB video of all 9 cameras, calibration, the HoloLens pose, MANO hand pose and mesh, 3D and 2D hand
keypoints, object poses and textured meshes, RealSense depth (10-bit AV1 video, coloured by the camera's video in 3D),
segmentation masks of the objects and hands, sequence metadata.
**Not logged yet:** lens distortion, the raw depth sensor's calibration (the shipped depth is already registered to
the colour camera), and the untextured meshes.
Inventory: [hocap.md](hocap.md#raw-inventory).

## HOT3D

![HOT3D: hand and object meshes around the Aria frustums, and the RGB and SLAM views](media/datasets/hot3d.webp)

*`hot3d-aria__P0001_4bf4e21a` at mid-sequence: the hand meshes, the object meshes and the Aria frustums, following the
headset (left); the RGB and both SLAM cameras with the projected hands (right).*

Hand-object interaction, recorded by Aria glasses or a Quest 3.
**Logged:** the cameras, the Aria IMUs, the headset trajectory, UmeTrack and MANO hands, object poses and meshes.
**Not logged yet:** the MPS outputs, 2D boxes, eye gaze and the preview videos.
Inventory: [hot3d.md](hot3d.md#raw-inventory).

## Insta360

![Insta360: SLAM map points and trajectories, and both fisheye lenses](media/datasets/insta360.webp)

*`insta360__VID_20261113_145021_00_003` at 42 s: the map points and trajectories of our own SLAM layer on this segment
(left); both fisheye lenses with the tracked features (right).*

Our own clips from an Insta360 dual-fisheye camera.
**Logged:** both lenses, the IMU, exposure, the lens calibration, and the derived panorama and cube faces.
**Not logged yet:** the low-resolution previews, thumbnails and the card's index files.
Inventory: [insta360.md](insta360.md#raw-inventory).

## LaMAria

![LaMAria: the rig in the control-point cloud, the SLAM and RGB cameras and IMU plots](media/datasets/lamaria.webp)

*`lamaria__R_01_easy` at mid-sequence: the rig and the points (top left), the rig that follows the path (bottom left),
the SLAM and RGB cameras (right), both IMUs (bottom).*

Aria Gen1 recordings with surveyed ground truth.
**Logged:** the RGB and SLAM cameras, both IMUs, calibration, the pseudo ground truth and the control points.
**Not logged yet:** the magnetometer, barometer, GPS and beacons, the ASL and rosbag copies, and the IMU noise model.
Inventory: [lamaria.md](lamaria.md#raw-inventory).

## MAMMA

![MAMMA: two SMPL-X bodies among the Vicon cameras, and eight camera views](media/datasets/mamma.webp)

*`mamma-eval__dance__250225_WestCoastSwing_Improv22_03675_03676_1` at 1 s: two SMPL-X bodies among the camera frustums
(top); eight of the 32 cameras with the projected keypoints (bottom).*

Markerless and marker-based multi-person motion capture (eval, dance, multiple people, iPhones).
**Logged:** all cameras, the Vicon lens, SMPL-X parameters, keypoints and mesh, masks, markers and visibility.
**Not logged yet:** the portrait camera copy, file paths, and the 32-camera dance variant.
Inventory: [mamma.md](mamma.md#raw-inventory).

## MammaSyn

![MammaSyn: rendered SMPL-X bodies among the cameras, and the eight rendered views](media/datasets/mamma-syn.webp)

*`mamma-syn__b1_all_2-6_C_200_00__be_zKWfBuy3QUaE_seq_000110` at 2.4 s: the SMPL-X bodies and the camera frustums (top);
the eight rendered cameras with the projected keypoints (bottom).*

Synthetic renders and BEDLAM clips with SMPL-X ground truth.
**Logged:** the frames, cameras, SMPL-X parameters, keypoints and mesh, masks, visibility and contacts.
**Not logged yet:** the camera-frame copies of the body, the crop boxes and the training lists.
Inventory: [mamma-syn.md](mamma-syn.md#raw-inventory).

## Monado SLAM (MSD)

![Monado SLAM: the headset path, four grey cameras, IMU and magnetometer plots](media/datasets/msd.webp)

*`msd-g2__MGO_others__MGO01_low_light` at mid-sequence: the ground-truth path (top left), the rig that follows it
(bottom left), the four grey cameras (right), gyroscope, accelerometer and magnetometer (bottom).*

VR headsets (Valve Index, HP G2, Samsung Odyssey+) in everyday rooms.
**Logged:** the grey cameras, the IMU, the magnetometer, calibration and the ground truth.
**Not logged yet:** the raw and extra CSVs, the other calibrations, the calibration recordings and the previews.
Inventory: [msd.md](msd.md#raw-inventory).

## RoboCap

![RoboCap: a SLAM trajectory and four of the six fisheye views](media/datasets/robocap.webp)

*`robocap__f408193e6447b3b0__s00000008` at mid-sequence: the trajectory of our own SLAM layer on this segment (left);
four of the six fisheye cameras (right).*

Our own head-worn capture cap with six fisheye cameras.
**Logged:** the six videos, the dev0 IMU, the factory calibration and the cap mesh.
**Not logged yet:** the other two IMUs, the magnetometer and the Kalibr reports.
Inventory: [robocap.md](robocap.md#raw-inventory).

## SelfCap

![SelfCap: Quest hands in 3D, the OAK and Quest views, and the four phones](media/datasets/selfcap.webp)

*`selfcap__2025-11-24__027d8215__ep001` at 61 s: the Quest hands and the OAK frustum in 3D (top left); the OAK RGB and
stereo pair and the Quest pair (top right); the four phones (bottom).*

Our own exo and ego capture: four phones, an OAK camera and a Quest.
**Logged:** all nine cameras, phone audio, the OAK IMU, the Quest head pose and hands.
**Not logged yet:** the Quest body poses, the magnetometer, and the session records.
Inventory: [selfcap.md](selfcap.md#raw-inventory).

## SHOW3D

![SHOW3D: hands and back-rig cameras in 3D, the caption, the headset and back-rig views](media/datasets/show3d.webp)

*`show3d__LSU826__cancoke_shake_89d0` at 25 s: the hands and the camera frustums in the back-rig frame, and the caption
(left); the two headset cameras (right); the eight back-rig cameras (bottom).*

Hand-object capture with a back rig and a Quest 3.
**Logged:** all ten cameras, calibration, blur boxes, UmeTrack hands and meshes, object poses and models, captions.
**Not logged yet:** the v1 hand poses, the local landmarks and the visualization videos.
Inventory: [show3d.md](show3d.md#raw-inventory).

## TartanAir V2

![TartanAir V2: the rig path, stereo pinhole views and IMU plots](media/datasets/tartanair.webp)

*`tartanair-pinhole__ArchVizTinyHouseDay_easy_P003` at 7.5 s: the path (top left), the rig that follows it (bottom
left), the front stereo pair (right), gyroscope and accelerometer (bottom).*

Simulated trajectories with many camera models and ground-truth labels.
**Logged:** the front stereo pair as pinhole, fisheye or equirect, the IMU and the ground-truth pose.
**Not logged yet:** the cube faces, depth, segmentation, flow, events and lidar.
Inventory: [tartanair.md](tartanair.md#raw-inventory).

## TUM-VI

![TUM-VI: the rig path, the stereo fisheye pair and IMU plots](media/datasets/tum-vi.webp)

*`tum-vi__corridor1` at mid-sequence: the path (top left), the rig that follows it (bottom left), the stereo pair
(right), gyroscope and accelerometer (bottom).*

A handheld visual-inertial rig in rooms, corridors and halls.
**Logged:** the stereo pairs as 8-bit video, the IMU, calibration, the noise model and the motion-capture ground truth.
**Not logged yet:** the photometric calibration, exposure times and DSO's copies.
Inventory: [tum-vi.md](tum-vi.md#raw-inventory).

## UmeTrack

![UmeTrack: the skinned hands in 3D and the four fisheye views](media/datasets/umetrack.webp)

*`umetrack__real__hand_hand__training__user_03__recording_05` at mid-sequence: the hand mesh, keypoints and camera
frustums in 3D (left), the four fisheye views (right).*

Hand tracking from a headset's four grey fisheye cameras.
**Logged:** the four views, calibration, the headset pose, joint angles, wrist poses, keypoints and the mesh.
**Not logged yet:** the per-frame poses of cameras 1 to 3, and the training shards.
Inventory: [umetrack.md](umetrack.md#raw-inventory).

## VSLAM-LAB

![VSLAM-LAB: a TUM RGB-D sequence with the point cloud, RGB and depth](media/datasets/vslam-lab.webp)

*`vslam-lab-rgbdtum__rgbd_dataset_freiburg1_360` at mid-sequence: the points and path (left), the RGB and depth frames
(top right), and our own keyframe depth and normals layers on the same segment (bottom right).*

SLAM benchmarks (7-Scenes, KITTI, TUM RGB-D, EuRoC) read through VSLAM-LAB's common layout.
**Logged:** the listed RGB frames, paired depth, the IMU where a benchmark has one, calibration and ground truth.
**Not logged yet:** the upstream archives, the TUM accelerometer, the KITTI colour pair and the training splits.
Inventory: [vslam-lab.md](vslam-lab.md#raw-inventory).

## WildCap

![WildCap: three ego streams and four exo phones, videos only](media/datasets/wildcap.webp)

*`wildcap-selfcap__2025-11-24_027d8215_ep001` at 61 s: the three ego streams (top) and the four exo phones (bottom);
videos only, no calibration.*

Your own footage: videos only, calibrated by later layers.
**Logged:** the exo and ego videos.
**Not logged yet:** audio and `.mov` files.
Inventory: [wildcap.md](wildcap.md#raw-inventory).
