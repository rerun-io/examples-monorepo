# simtwin

> **Status: experiment, not merged (kept for reference).**
> Round 1 (single-surface clothed person, room shell + furniture, MuJoCo verification, Rerun layer, HTML review page) is the default pipeline.
> Round 2 (separate hair, glasses, garment, and shoe meshes) is **experimental** and was stopped early before GPU part-mask refinement. Round-2 modules and CLIs live behind opt-in entry points and do not change the Round-1 default path.

Reconstruct a multi-camera FORM-HOI office capture in a shared, metre-scale room frame. Score the room and person against the four calibrated cameras, then test whether simulated MuJoCo contacts reproduce the tracked bin drag.

## What works

- **Room evidence and shell reuse (Stage A).** Fusing masked stereo depth and RGB across 64 frames produces clean empty-room plates, a 592k-point room cloud, floor/ceiling/wall planes, and 37 inventory boxes. Across 286 local FORM-HOI episodes (77 calibration sessions), rigid Kabsch camera alignment brings 286/286 rigs within 1.3 cm (90/286 before alignment), and 30/30 sampled dates match the static shell at 1.04 cm median depth error versus 22.8 cm on an opposite-view control. One static shell works across dates; desks, chairs, and boxes move per day, and a white backdrop covers one wall from May onward.
- **Procedural Blender room + calibrated renders (Stage B).** 50 compiled instances (6 switchable shell parts + 44 furniture/prop instances, 304 convex colliders, 12 articulated joints) with projected real-pixel textures for carpet, boxes, and whiteboard reach 20.73 dB PSNR / 0.727 SSIM on 16-spp CPU Cycles (20.52 dB / 0.734 on 128-spp OptiX) and 3.70 cm median depth error against the fused room cloud.
- **Zero-refit shell transfer to a second date.** Applying the February 20 shell via rigid Kabsch alignment (8.34 mm max camera residual) to April 7 (`2026-04-07_13-27-49_big_fish_hook_rotate_01`, 163 frames, zero furniture refit) yields 3.52 cm median shell depth error and improves the Round-1 person from 0.829 to 0.871 visibility-filtered IoU (14.42 -> 10.17 mm depth) with zero code changes to `person.py`.
- **MuJoCo scene build and settling (Stage D).** All 50 room instances plus a 28-hull hollow bin compile in MuJoCo 4.2.0 double precision. After authored collision-free placement and QP check (max residual 0.0037 mm), 39/39 free bodies stay stable over 10 s of gravity settling and 12/12 joint sweeps run collision-free.
- **Rerun layer and review page (Stage E).** Synchronizes `frame_index` and `video_time` with the dataforge recording ID, renders a cut-away 3D view with switchable shell parts and plain 2D capture cameras by default, and exports a responsive static HTML review page.

## What does not work (yet)

- **Free-contact bin drag fails.** Hand capsules push and tip the hollow bin instead of gripping the rim (median position error 64.7 cm, final 126.6 cm, max tilt 87.7°, tipped). A 60 N soft rim pull also tips (final 70.9 cm). Only tracked-contact assistance (90 N pull + 18 N·m upright couple, floor collisions on) keeps the bin upright (8.07 cm median pos, 23.65° max tilt) with a 11–15 s U-turn yaw stumble (122.8° peak yaw). Keep tracked poses as the visual default and treat simulated poses as a diagnostic.
- **Single-surface person appearance (Round 1) looks poor at 100% zoom.** SOMA-X `low` (4,505 vertices) with one normal-offset mesh averages across poses and cameras, smearing the face, hair, hands, and shoes and missing hair volume, loose trouser cuffs, and sneaker soles.
- **Experimental separate-mesh person (Round 2) did not finish beating Round 1 on every crop.** It improved union PSNR (`17.36 -> 17.96 dB`), union SSIM (`0.511 -> 0.585`), and visible IoU (`0.853 -> 0.870`), and beat Round 1 on `face`, `hair`, and `top` union metrics with clean trouser hems and zero poke-through. It still trailed Round 1 on overall intersection PSNR (`22.56` vs `23.37 dB`), `hands` (`21.08` vs `23.33 dB`), `trousers` intersection (`22.49` vs `23.65 dB`), `shoes` intersection (`17.43` vs `18.46 dB`), and overall depth (`21.0` vs `16.2 mm`) when stopped before the SAM 3 GPU mask pass.

## Pipeline stages

### Round 1 (default)

| Stage | Module / CLI | Main outputs |
|---|---|---|
| A · Room evidence | `tools/room_evidence.py` | Empty-room plates, `room_cloud.ply`, `inventory.json`, `room_planes.json`, `room_sharing.json` |
| B · Scene | `tools/compile_scene.py` | `compiled_manifest.json`, visual GLBs, convex STLs, calibrated renders, `room_eval.json` |
| C · Person (default) | `tools/person.py` | Bare/clothed SOMA-X `low` GLBs, 2048² texture, `person_track.rrd`, `person_metrics.json` |
| D · Physics | `tools/physics.py` | `mjcf/scene.xml`, `replay.rrd`, `physics_report.json` |
| E · Review | `tools/build_layer.py`, `tools/build_page.py`, `tools/transfer.py` | `simtwin.rrd`, `merged.rrd`, `blueprint.rbl`, static HTML review page |
| Optional Cycles | `tools/gpu_polish.py` | High-sample Cycles room views + sRGB-calibrated actor hero renders |

[Office scene](scenes/form_hoi_office/) holds instance specs and reusable Blender object programs ([contract](scenes/form_hoi_office/CONTRACT.md)). [plan.md](plan.md) documents dataset capture requirements, future adapters, and Round-2 lessons.

### Round 2 (experimental — opt-in person modules)

All Round-2 person work lives in separate files (`person_eval.py`, `person_align.py`, `part_masks.py`, `person_parts_io.py`, `person_hair_body.py`, `person_garments.py`, `garment_edges.py`, `person_shoes.py`, `person_textures.py`, `person_sim.py`, `person_page.py`) and CLIs (`tools/eval_person.py`, `tools/align_person.py`, `tools/part_masks_sam3.py`, `tools/part_masks_cpu.py`, `tools/build_hair_body.py`, `tools/build_garments.py`, `tools/build_shoes.py`, `tools/solve_person_textures.py`, `tools/build_person_r2.py`, `tools/build_person_page.py`).

## Round-1 measured results

Main episode: `2026-02-20_17-04-41_blue_trash_can_drag_003` (1,071 frames, 30 Hz, 1536×1152 × 4 Hawk cameras).

| Measurement | Result |
|---|---|
| Room depth (108,698 shared pixels, 50 instances) | Median 3.70 cm, mean 10.56 cm, 60.1% within 5 cm (in-sample vs fused cloud) |
| Room RGB (16-spp CPU Cycles) | Mean 20.73 dB PSNR / 0.727 SSIM (front 19.90, back 22.61, left 21.18, right 19.24) |
| Room RGB (128-spp OptiX Cycles, 69 s) | Mean 20.52 dB PSNR / 0.734 SSIM (front 20.06, back 22.07, left 20.98, right 18.96) |
| Hero sRGB actor calibration (front f=210, 48-spp CPU) | 1 scalar gain each: person 1.9036, bin 1.0153; face ΔRGB 27.0 -> 1.8/255, shoes 29.3 -> 4.5/255 |
| Person (Round 1, 25 held-out frames) | Visibility-filtered IoU 0.784 -> 0.858, depth 20.53 -> 16.07 mm, within 5 cm 85.5% -> 89.9% |
| Shell sharing (286 episodes, 77 calibrations) | 286/286 within 1.3 cm after Kabsch (90/286 raw); 30/30 dates match at 1.04 cm depth vs 22.8 cm control |
| Transfer test (`big_fish_hook_rotate_01`, 163 frames) | Max camera residual 8.34 mm; Feb shell 3.52 cm depth on Apr 7; person IoU 0.829 -> 0.871, depth 14.42 -> 10.17 mm |
| MuJoCo settling (51 bodies, 39 free, 12 joints) | Authored placement 0 pairs > 1 mm before QP (max residual 0.0037 mm); 39/39 stable over 10 s; 12/12 sweeps clean |
| Bin replay: free contact / 60 N soft pull | Both tip past 45° (final error 126.6 cm / 70.9 cm, max tilt 87.7° / 87.8°) |
| Bin replay: tracked-assisted (90 N + 18 N·m, floor on) | Active 884 frames, floor contact 816/1,071; median 8.07 cm, final 14.38 cm, max tilt 23.65°, 11–15 s yaw stumble 122.8° |

## Round-2 person findings (1536×1152 full-res, 12 fixed held-out frames × 4 views)

Evaluated on fixed held-out frames `(10, 97, 185, 228, 316, 403, 447, 535, 666, 753, 841, 1016)` with exact AlexNet LPIPS v0.1, never used for fitting.

### Step 0 error split (one cause swapped at a time from Round 1)

| Cause | Inter PSNR (Δ) | Union PSNR (Δ) | LPIPS union (Δ) | Main takeaway |
|---|---:|---:|---:|---|
| Round-1 baseline (`low`, 4.5k verts) | 23.37 dB | 17.36 dB | 0.2389 | -6.01 dB inter->union penalty from missing hair/cuffs/soles |
| `(b)` Perfect texture on R1 mesh | 60.00 dB | 18.79 (+1.43) | 0.1496 (-0.0893) | Silhouette/topology caps R1 union PSNR below 19 dB |
| `(c)` Native UV + `mid`-LOD (18k) oracle | 34.01 (+10.64) | 18.76 (+1.40) | 0.1945 (-0.0444) | `mid`-LOD + `uv_coord_st2` eliminates UV/tile blur |
| `(a)` 2D oracle shift per frame | 24.47 (+1.10) | 18.02 (+0.66) | 0.2206 (-0.0183) | Residual shifts: whole 0.0 px, face 2.5 px p90, hands 2.0/11.2 px, shoes 4.4/10.8 px |
| `(d)` Per-camera RGB affine | 24.21 (+0.85) | 17.56 (+0.20) | 0.2349 (-0.0040) | Small real gain from exposure matching |
| `(e)` Bilinear + 2×2 SSAA | 23.39 (+0.02) | 17.43 (+0.07) | 0.2052 (-0.0337) | Free LPIPS improvement in the software scorer |

### Separate-mesh scores by crop (Round 1 vs Round 2 `combined_v2` + latest part updates, CPU masks only)

| Crop | Round 1 (inter / union / LPIPS_u / IoU) | Round 2 latest (inter / union / LPIPS_u / IoU) | Notes |
|---|---|---|---|
| **Overall** | 23.37 / 17.36 dB / 0.2389 / 0.853 (16.2 mm) | 22.56 / **17.96 dB** / 0.2478 / **0.870** (21.0 mm) | `combined_v2` before sleeve & skinned-shoe merges |
| `face` | 20.84 / 16.31 dB / 0.2004 / 0.867 | **20.89 / 17.72 dB / 0.1783 / 0.900** | Beats R1; 4k frontal skin + 0.55 mm dark wire glasses |
| `hair` | 21.14 / 15.45 dB / 0.2244 / 0.829 | 21.12 / **16.76 dB / 0.1701 / 0.872** | Beats R1 on union/LPIPS/IoU; real rear bun volume, 0 scalp pokes |
| `top` | 24.00 / 17.48 dB / 0.2305 / 0.885 | **24.45 / 19.45 dB** / 0.2601 / **0.922** (18.2 mm) | Wrist-length cuffs, clean neckline, 0 poke-through |
| `hands` | 23.33 / 19.96 dB / 0.1883 / 0.852 | 21.08 / 18.67 dB / **0.1622** / 0.829 | Wrist cuff fix gained +1.74 dB; residual shift from Step 1 arm drag |
| `trousers` | 23.65 / 18.15 dB / 0.2783 / 0.862 | 22.49 / 18.11 dB / 0.2942 / **0.868** (22.8 mm) | Clean closed horizontal ankle hems, 0 poke-through |
| `shoes` | 18.46 / 15.77 dB / 0.2851 / 0.722 | 17.43 / **15.93 dB / 0.2665 / 0.810** (39.3 mm) | LBS-skinned watertight sneakers, real capture stripes, 0 poke-through |

### Key technical findings from Round 2

1. **Head, hand, and foot pose vs Step 1 alignment.** The apparent twisted head in `combined_v1` was **not** a broken SOMA head joint (`Neck1`/`Neck2`/`Head` moved `< 1°`, and projected eye joints sat on the pupils); it came from `person_hair_body.py`'s frontal-frame picker grabbing a bent/sideways frame. However, Step 1 (`person_align.py`) had a real structural flaw: fitting the **bare** SOMA body to the **clothed** human mask with a `-12 mm` depth offset dragged the bare skeleton downward `-18 mm` into the sneaker soles and shifted `RightHand` by up to `52.5 mm` (`39.6 mm` at `f=10`) and feet by `30–33 mm` into the baggy trousers.
2. **Depth inflation on top of bare SOMA.** Bare Step-1 `mid`-LOD is already `-2.5 mm` in front of observed stereo depth (`20.24 mm` median error). Uniform `+10–18 mm` outward garment/shoe padding therefore pushed front/back surfaces `15–25 mm` in front of stereo depth (raising composite depth from `16.2 mm` to `21.0 mm`). Tight `2–4 mm` clearance where fabric hugs the body, with loose radius only where masks and depth demand it, is required.
3. **Mask quality and Episode-2 transfer.** CPU heuristic part masks bled shadow/carpet pixels into hairlines and shoes; a 4-crop CPU smoke test of `tools/part_masks_sam3.py` (`facebook/sam3`) separated hair, bun, glasses (front only), skin, top, trousers, and shoes cleanly. Episode 2 (`big_fish_hook_rotate_01`, 163 frames) completed Step 0 (`19.71 dB` inter) and Step 1 (`21.58 dB` inter, `0.50 px` whole / `1.41 px` face / `0.00 px` shoe shift), revealing three generalization requirements now wired into the experimental code: episode-scoped holdouts, mask-evidence glasses/bun detection, and preserving dark arm tattoos instead of red-dominant skin filtering.
4. **MuJoCo `<flexcomp>` cloth diagnostic.** A 320-vertex pinned cloth panel driven by the aligned torso capsule ran 5.0 s stably (`max_disp 0.252 m`, `max_speed 0.496 m/s`, `max_pen 0.99 mm`, `final KE 0.000338 J`).

## How to run it again

Configure paths through environment variables (no machine-specific paths are hardcoded):

```bash
export SIMTWIN_RAW_ROOT=/path/to/dataforge-raw/form-hoi
export SIMTWIN_DATAFORGE_ROOT=/path/to/dataforge-small/form-hoi
export SIMTWIN_SCRATCH_ROOT=/path/to/simtwin-work
export SIMTWIN_BLENDER_BIN=/path/to/blender   # Blender 5.2.2 LTS
```

Ensure a cached SOMA-X snapshot containing `SOMA_neutral.npz` exists under `~/.cache/huggingface/hub/models--nvidia--SOMA-X/snapshots/` (or pass `--assets`). From `packages/simtwin`:

```bash
W="$PWD/run_out/reproduction"
mkdir -p "$W"
run_cpu() {
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    pixi run --frozen -e simtwin-dev python "tools/$1.py" "${@:2}"
}

# Round-1 default pipeline
run_cpu room_evidence --out "$W/room_evidence"
run_cpu compile_scene --evidence "$W/room_evidence" --out "$W/room_objects"
run_cpu person --output "$W/person"
run_cpu physics --manifest "$W/room_objects/compiled_manifest.json" --output "$W/physics"
run_cpu build_layer --out "$W/layer_page" \
  --manifest "$W/room_objects/compiled_manifest.json" \
  --inventory "$W/room_evidence/inventory.json" \
  --person-track "$W/person/person_track.rrd" \
  --replay-rrd "$W/physics/replay.rrd" \
  --physics-report "$W/physics/physics_report.json"

# Optional Cycles pass (CPU smoke or GPU)
run_cpu gpu_polish --work "$W" --device cpu --samples 4 --scale 0.25 --out "$W/smoke"

# Experimental Round-2 person pipeline (opt-in)
run_cpu eval_person --out "$W/person_r2/step0"
run_cpu align_person --out "$W/person_r2/step1"
# GPU part masks (requires cached facebook/sam3 and `sam3` env):
# pixi run --frozen -e sam3 python tools/part_masks_sam3.py --device cuda --out "$W/person_r2/part_masks_sam3"
run_cpu part_masks_cpu --out "$W/person_r2/part_masks_cpu"
run_cpu build_hair_body --step1 "$W/person_r2/step1" --part-masks "$W/person_r2/part_masks_cpu/2026-02-20_17-04-41_blue_trash_can_drag_003" --out "$W/person_r2/parts_p3"
run_cpu build_garments --step1 "$W/person_r2/step1" --part-masks "$W/person_r2/part_masks_cpu/2026-02-20_17-04-41_blue_trash_can_drag_003" --out "$W/person_r2/parts_p4"
run_cpu build_shoes --step1 "$W/person_r2/step1" --part-masks "$W/person_r2/part_masks_cpu/2026-02-20_17-04-41_blue_trash_can_drag_003" --out "$W/person_r2/parts_p5"
```

## Next steps (if picked up later)

1. **Run `tools/part_masks_sam3.py` on GPU (~3 min for both episodes)** so hairlines, temple strands, cuffs, hems, tattoos, and sneakers fit exact masks instead of CPU heuristics.
2. **Fix Step 1 alignment with part masks:** constrain `person_align.py` using *only* visible bare-skin and shoe masks (never pull bare limbs toward baggy trousers/sleeves, and remove the uniform `-12 mm` depth shift on bare skin/feet).
3. **Re-run the already-merged tighter garment/shoe/head builders + unified `solve_person_textures.py`** on SAM 3 masks and verify every crop (`face`, `hair`, `hands`, `top`, `trousers`, `shoes`) beats Round 1 on both intersection and union PSNR, SSIM, LPIPS, and depth (`<= 16 mm`) before promoting Round 2 over Round 1.
4. **For free-contact manipulation:** replace rigid hand capsules with articulated finger colliders (or MANO/SOMA finger contact + rim friction) and benchmark on HO-Cap where contact-free release motion is directly observable.
