# Taking simtwin beyond FORM-HOI

> **Status: experiment, not merged (kept for reference).** Round 1 validated the end-to-end room + person + MuJoCo + Rerun pipeline on two FORM-HOI dates; Round 2 explored separate person meshes (hair, glasses, garments, shoes) and stopped early before GPU part-mask refinement.

Start with HO-Cap to test hand contact against measured object motion. Then build one reusable EPFL kitchen. Keep the dataset adapter responsible for clocks, units, camera conventions and source labels. Give the room builder, body fitter and simulator the same metric inputs for every dataset.

## Minimum capture

Use synchronized RGB video from at least two calibrated static cameras with overlapping views of one person interacting with an object. Require intrinsics, distortion, extrinsics with a known baseline in metres, and a floor plane with gravity direction. Fit the floor from static points if necessary. Set the floor to zero and positive Z up. A moving headset supplies extra evidence only when its pose and clock are known.

Check synchronization at first contact. Triangulate the wrist and a rigid point on the object, then project both into each camera. A consistent displacement suggests calibration error. A displacement that grows with speed suggests clock skew. Resolve either before fitting contact or estimating friction.

## Replace missing measurements

| Gap | Replacement and check |
|---|---|
| Stereo or sensor depth | Run multi-view stereo on static background frames. For sparse texture, use DMap, DepthAnythingV3 or MoGe. Align predictions to colsfm points scaled by the measured camera baseline. Check depth against a held-out view and keep invalid pixels separate from free space. |
| Human and object masks | Prompt SAM2 in `packages/sam2-streaming` or SAM3 in `packages/sam3` with 2D boxes and clicks or projected 3D points. Track separate identities. Check cross-view agreement at the fingers and rim. Re-prompt after occlusion. |
| Body track | Run SAM 3D Body through `packages/posekit` on synchronized views. Use `packages/somafit` and the `packages/selfcap-soma` fitting workflow to solve one SOMA-X identity across frames. Fit pose per frame with reprojection, depth, temporal and foot constraints. Check wrist alignment independently. |
| Handled mesh and 6-DoF pose | Fuse masked views in object coordinates. For cavities or thin parts, author a SimNet++ style object program with measured dimensions, separate visual and collision meshes, and explicit joints. Initialize FoundationPose on a clear frame. Refine with multi-view ICP, check silhouette and depth, and flag symmetry or tracking loss. |

Build the background from frames where each surface is visible. Keep inferred backs and undersides marked. Register each new date to fixed landmarks, compare masked backgrounds before and after alignment, and include a mismatched room as a control. FORM-HOI has one static shell and rig for all 286 episodes after Kabsch camera alignment. Movable desks, chairs, and boxes shift per day. From May, a white backdrop cloth covers one wall. One shell for all days, furniture per day. All 286 local episodes share a rig name, yet only 90 pass the raw 2 cm extrinsics check; after rigid Kabsch camera re-alignment, all 286 align within 1.3 cm, and 30/30 sampled calibration dates match the static shell at 1.04 cm median depth error versus 22.8 cm for the opposite-view control.

<div style="break-before:page"></div>

## First six adapters

Rank by how well each capture isolates one new source of error. The [dataforge inventory](../dataforge/docs/datasets.md) distinguishes recorded signals from layers available to consumers.

| Rank and dataset | Available evidence | First experiment |
|---|---|---|
| 1 · HO-Cap | Eight static RealSense RGB-D cameras, HoloLens, MANO hands, masks, textured meshes and 6-DoF object poses. | Reuse the small tabletop room. Fit the missing full body across views. Hold back object poses to score free motion after release. |
| 2 · EPFL Smart Kitchen | Nine static external cameras, HoloLens, SMPL body and MANO hands in a shared kitchen. | Estimate missing depth with DMap or DA3. Use SAM3 masks, author cabinet and utensil programs once, then track handles and utensils per episode. |
| 3 · Harmony4D | About 20 static GoPros, Aria and SMPL bodies. | Exploit the calibrated ring for stereo depth. Add masks and object models. Extend tracking to multiple people with separate identities before scoring mutual contact. |
| 4 · MAMMA | Calibrated Vicon or iPhone views, SMPL-X, markers and evaluation masks. | Select fixed views. Add multi-view stereo, object programs and pose tracking. Use markers to check retargeted wrists. |
| 5 · Assembly101 | Eight static external and four ego views, 2D and 3D hand keypoints. | Start with one tabletop assembly. Recover depth, fit a body where visible, reconstruct individual parts and track each pose through insertion. |
| 6 · SelfCap | Four static phones, OAK stereo and Quest hands. The catalog lists OAK RGB and IMU. | Wire OAK depth, room capture and the calibrated `selfcap-soma` body layer. Scan the handled object and register its pose to the phone rig. |

## One body standard for simtwin and dataforge

Choose **SOMA-X**. Its 77-joint skeleton matches the existing `soma` layer. The topology family provides UVs and semantic regions including `segment_head`, `segment_torso`, `segment_feet` and `segment_hair`. Use `xlo` (1.1k vertices) for previews, `low` (4.5k) for fitting and `mid` (18k) for close inspection. Fit clothing offsets along normals from fused depth. Keep the underlying skeleton stable and evaluate both surfaces on identical visible pixels.

**MHR → SOMA-X.** Use `identity_model_type="mhr"` with 45 identity and 68 scale parameters. Use `SOMA_wrap_lod1.obj` for surface correspondence and transfer joint rotations and root motion through the native pose mapping in py-soma-x and somafit. Check units and joint frames before comparing surfaces. MHR `lod1` retains raw detail at 18.4k vertices. The [FORM-HOI smoke check](../dataforge/docs/form-hoi.md) measured 2.4 and 4.8 mm surface error at `low`, versus 10.6 and 14.4 mm at `xlo`. Retain MHR as a reference for fine contact.

**SMPL and SMPL-X → SOMA-X.** Use the shipped `SMPL/` assets from the cached NVIDIA SOMA-X model for EPFL and Harmony4D, and `SMPLX/` for MAMMA. Retarget rest shape first, then joint motion. Refine against visible landmarks and depth. Compare feet, fingertips and silhouette in held-out views before accepting each conversion.

## Lessons from the Round-2 person experiment

Round 2 measured the Round-1 person at full 1536×1152 resolution on 12 fixed held-out frames and tested separate switchable meshes (`body_skin`, hidden grey `body_collision`, `hair`, `glasses`, `top`, `trousers`, `shoes`). Four lessons apply to any future adapter:

1. **Do not align a bare body to a clothed human mask.** Pulling SOMA-X `mid` toward the full clothed silhouette with a uniform `-12 mm` depth offset shifted bare hands up to 52.5 mm and feet 30–33 mm into baggy garments and sneaker soles. Pose refinement must use part-specific masks (bare face/hands and shoes only) and zero depth bias on exposed skin.
2. **Use SAM 3 part masks before fitting garment boundaries or textures.** Heuristic CPU masks bleed carpet and shadow edges into hairlines and shoes. A 4-crop CPU smoke run of `facebook/sam3` cleanly separated hair, rear bun, thin glasses, skin, top, trousers, and shoes; run it on GPU (~3 min per pair of episodes) as the first step of any multi-part person pass.
3. **Keep rigid-vs-skinned boundaries explicit.** Rigid shoe lofts ballooned around toe flexion over 1,071 frames; LBS-skinned closed sneaker shells fixed volume and raised shoe IoU from `0.722` to `0.810` with zero poke-through. Keep cloth clearance tight (`2–4 mm`) on body-hugging surfaces so stereo depth stays near or below the Round-1 `16.2 mm` baseline.
4. **Gate every part per crop against the single-surface baseline.** Evaluating both mask intersection and mask union at 1536×1152 with AlexNet LPIPS exposed regressions (short sleeves hurting `hands`, uniform thickness inflating depth) that aggregate IoU hid. Separate meshes beat Round 1 on `face`, `hair`, and `top` union PSNR/IoU (`+1.3` to `+2.0 dB`), while `hands`, `trousers` intersection, and `shoes` intersection need the SAM 3 mask pass and bare-skin-only pose refinement before replacing the Round-1 default.
