# studiorecon

A few calibrated, synchronized cameras to a room and its moving people as Gaussian splats, as Rerun layers. The idea is
[StudioRecon](https://sisyphm.com/studiorecon-page/) ([paper](https://arxiv.org/abs/2607.09125)); the stages are this
repository's own packages.

## Stages

Each stage reads the clip and the layers before it from a scene folder, `<folder>/<layer>/<segment>.rrd`, and writes its
own layer there; trained models are checkpoints beside their layer (`contract.checkpoint_file`). A stage is
skipped when its files exist and none is older than those of an earlier stage. The clip holds the input cameras only, so no later stage can see a held-out camera's picture. One stage,
`views`, is also told where all cameras of the recording stand; that is the public calibration, and it takes nothing else from it.

| Stage | Function | Reads | Writes |
| --- | --- | --- | --- |
| clip | `clip.read_cameras`, `clip.write_clip` | the source segment | `clip` |
| masks | `masks.write_people_masks` / `read_people_masks` | `clip` | `people_masks` (posekit's layer) |
| joints (not with `--people body`) | `joints.write_joints(folder, segment)` / `read_joints(local, clip) -> Joints` | `clip`, `people_masks` | `joints` |
| views | `generated_room.build_generated_room(folder, segment, stands, caption, seed)` | `clip`, `people_masks`, positions of all cameras | `generated_room` |
| refine | `room.refine_room(folder, segment, config, seed, caption)` | `clip`, `people_masks`, `generated_room` | `refined_room` + checkpoint of the half-trained room |
| room | `room.build_room(folder, segment, config, seed)` | `clip`, `people_masks`, `generated_room`, `refined_room` + checkpoint | `room` + checkpoint |
| bodies (only with `--people body`) | `body_fit.build_bodies(folder, segment)` / `read_bodies(local, clip) -> tuple[Body, ...]` | `clip`, `people_masks` | `bodies`: an SMPL-X body per person, fitted by mamma in its own environment (`$MAMMA_MANIFEST`, else this checkout) |
| held (only with `--held`) | `held.build_held(folder, segment)` / `read_held(local, clip)` | `clip`, `people_masks`, `bodies` | `held`: one long straight thing in each person's hand as a line in 3D, and the pixels that show it |
| people | `people.build_people(folder, segment, window, frames, config, seed)` | `clip`, `people_masks`, `joints` | `people_wNNN` + checkpoint |
| people with `--people body` | `people_on_bodies.build_people_on_bodies(folder, segment, window, frames, config, seed)` / `load_people(path, device)` | `clip`, `people_masks`, `bodies` | `people_wNNN` + checkpoint: splats on the bodies; no stage `scene` |
| scene | `scene.join_models(room, people) -> TrainedClip`, `scene.build_scene(folder, segment, window, frames)` | both checkpoints | `scene_wNNN` |
| (no stage yet) | `skinned_scene.load_models(room, people, device) -> SkinnedScene` | both checkpoints, people made with `--people body` | nothing: room and people drawn in one pass, for the scorer and from Python |
| score | `score.score_scene(...) -> Report` | the source segment (held-out cameras), the joined model | a `Report` as JSON |

## Generated views of the room

Four cameras leave most of a room unseen from other places, so ViewNeXt (`packages/viewnext-rerun`) draws 145 views of it:

1. `view_path.camera_loop` lays one closed loop around the middle of the camera stands, 1 m inside them, because a view with a
   tripod close in front teaches the room a tripod. It goes out to every input camera, where the generator has a photo to hold
   on to, and starts before the widest gap between them. It needs the positions of the stands, never their pictures; a recording
   that has only its input cameras works too, then these are the stands.
2. The request is the first frame of every input camera, the loop, and the scene's `caption`. Photos may have any shape
   (`canvas.fit_canvas`): ViewNeXt draws in 16:9, 4:3, 1:1, 3:4 and 9:16, and a photo goes whole onto the nearest of these, between
   black bars where the shapes differ. The views come back cut to the photo's shape, and the rim beside a bar is never used.
   ViewNeXt answers as a batch job in its own environment, `viewnext-oneshot`. The answer stays in `<folder>/generated_room/request_0` and is used again while the
   input cameras and the caption are the same; delete the folder to render anew.
3. The generator drifts from its cameras by some pixels, so `view_poses.fit_cameras` finds the camera that each view was really made with:
   SIFT points shared by the views and the input pictures, and a bundle adjustment that holds the input cameras (one to two minutes on
   the CPU). The layer keeps the asked and the fitted cameras, with the error and the number of points per view.
4. `room.add_views` puts the views beside the plates at their fitted cameras. A view with fewer than 30 points or over 4 px is dropped.
   70 % of the training looks at views, each weighs 0.2 to 0.6 of a plate, and people, sticks, things near the camera and the
   generator's mark are left out. The model keeps the input cameras only.

5. Half way through the training the room is refined once, as StudioRecon does, with ArtiFixer in place of Difix3D+. The stage `refine` trains the
   first 1,750 of 3,500 steps, draws that room from 240 more places, and cleans the pictures (`refine.refine_path`: the same loop, up and down
   by 15 % of its radius, the camera pitched to see the same point). The references are the plates. The stage `room` trains the other 1,750 steps with the
   cleaned views beside plates and generated views, at weight 0.7, as in the paper. What ArtiFixer
   drew as a person is left out. The people are trained afterwards, on the videos alone. Each stage is a process that can have its own hold
   of a shared GPU. `--no-refine-room` trains the room in one go without them.

**Memory:** ViewNeXt needs about 110 GB of RAM while it loads and about 8 GB of GPU memory; the stage `views` takes about 7 minutes, most of
it to load: with eight cameras at 4:3 (960x720) 414 s on an RTX 5090, 128 s of them the render, and 77 GB at the peak of the process. `refine` took
209 s there and `room` 97 s, before LPIPS was in the loss. A `views` that is stopped after the render goes on from the answer; `refine` and `room` start anew. The first run downloads its weights (`VIEWNEXT_MODELS`). `--no-generated-room` trains the room on the plates alone.

**From another project:** ViewNeXt needs libraries of its own, so it always runs in the environment `viewnext-rerun` of a pixi
manifest. In a checkout of this repository that is found by itself. When `studiorecon` is installed as a dependency, set

```bash
export VIEWNEXT_MANIFEST=/path/to/examples-monorepo/pixi.toml   # the file, not its folder
export VIEWNEXT_MODELS=/path/to/weights                         # optional; default: packages/viewnext-rerun/data/models there
```

`git clone --depth 1 https://github.com/rerun-io/examples-monorepo` gives such a file; `pixi install --locked -e viewnext-rerun` in the clone
installs the environment beforehand, else the first render does. Any manifest with an environment `viewnext-rerun` that has the task
`viewnext-oneshot` will do. Without one the stage stops and says what to set. There is no `tools/` folder in an installed package; the command is

```bash
python -c "import tyro; from studiorecon.apis.run import Config, main; main(tyro.cli(Config))" --benchmark scenes.toml --data <datasets> --scene <name> --output-dir <runs>
```

On an earlier loop on Sword, at the input cameras, the asked cameras were up to 8 px off and the fitted ones up to 3 px; 2 to 4 px when
the input picture itself was left out of the fit. Without an input picture within about 100 degrees a fit may be worse than the asked camera.

## Models and the command

`open4dgs` trains both the room (static rows) and the people. Room and people of a window go into one entity
(`contract.splats_entity`), because a viewer sorts only the splats of one entity among themselves.

The task `studiorecon` runs the stages in this order up to the scene, names the people who are not in the model and why, and
merges the layers that exist, but for the generated views, into `<folder>/<segment>.rrd` with their layout (`view.write_view`). `--stages` runs a part;
one process per stage frees the GPU between them. It takes a scene by name from a scene file, which fixes the recording, the
input cameras, the frames, the image size (1280x720 in `public.toml`), the caption and the seed; the stages never see the file's `held_out`
cameras. For a recording of your own, write such a file with `held_out = []`.

```bash
pixi run -e studiorecon --frozen studiorecon --benchmark benchmarks/public.toml --data <datasets> --scene sword --output-dir <runs>
rerun-canonical <runs>/sword/<segment>.rrd
```

### Many windows, one room

The cameras stand still, so the room of a recording is the same for every window of it. Build it once, from the frames of one scene of
the file, then give it to the others with `--room`:

```bash
studiorecon="pixi run -e studiorecon --frozen studiorecon --benchmark scenes.toml --data <datasets> --output-dir <runs>"
$studiorecon --scene take-000 --stages clip masks
$studiorecon --scene take-000 --stages views      # ViewNeXt; each stage is a process of its own and can have its own hold of a shared GPU
$studiorecon --scene take-000 --stages refine    # half of the training, then ArtiFixer
$studiorecon --scene take-000 --stages room
$studiorecon --scene take-001 --room <runs>/take-000/room/<segment>.pt   # clip, masks, joints, people, scene
```

- The value is the room's checkpoint. It is read and never written, `views`, `refine` and `room` do not run, and its age makes no stage old
  but `scene`, which is built again when the room is newer.
- The room may come from any frames and any seed. A room from other cameras, lenses or another image size is refused, and so is `--room`
  for a folder that has a room of its own.
- After a change to another room, delete the folder's `scene_w000`. `studiorecon-benchmark` scores only folders with their own room.
- From Python: `scene.build_scene(folder, segment, window, frames, room=<checkpoint>)`.

Relative paths start at `packages/studiorecon`. Both tasks refuse a folder whose clip, room or people were made from other
cameras, frames, another image size or another seed than the scene's: a camera that is held out now may have been an input then.

The scene layer `scene_wNNN` holds the splats three times, for views of the whole, of the room and of the people:

| Entity | Content |
| --- | --- |
| `/world/pred/studiorecon/window_NNN/splats` (`contract.splats_entity`) | room and people, one `AnimatedSogSplats3D` |
| `/world/pred/studiorecon/window_NNN/people_splats` (`contract.people_splats_entity`) | the people alone, one `AnimatedSogSplats3D` |
| `/world/pred/studiorecon/room/splats` (`contract.ROOM_SPLATS`) | the room alone, one static `GaussianSplats3D` |

For room and people together show the first one, never the other two in one view. The layout shows the first one. The animated ones need
`rerun-canonical` (a stock viewer shows one still pose) and exist only inside the window, on the timeline `frame_index`; the room has no time.

Conventions: metres; OpenCV camera axes; intrinsics with pixel centres at integers. gsplat and monoprior's rig depth put
the first centre at 0.5: add `clip.HALF_PIXEL` at the border of the call.

A camera draws nothing nearer than 0.3 m (`clip.NEAR_M`): the Gaussians there are its own housing and tripod, which the other cameras
saw and a real camera does not. The scores, the clean-up and the pictures that ArtiFixer gets all use this limit.

## Benchmark

`benchmarks/public.toml` fixes takes, cameras and frames; it was written before the first score. Later it got `authors_camera`, the one
camera per scene whose video StudioRecon's authors show, with their narrower field of view: extra rows, never part of the main ones.

`benchmarks/form_hoi.toml` has three recordings of FORM-HOI with four cameras each: three go in, each camera is held out once.
Its comments say how the clips were chosen and which shipped layers saw several cameras. It is not scored yet.

The task `studiorecon-benchmark` scores what a run folder holds against two pictures that cost nothing: the nearest input
camera's frame, unwarped, and one flat colour.

```bash
pixi run -e studiorecon --frozen studiorecon-benchmark --benchmark benchmarks/public.toml --data <datasets> --run <runs> --scenes sword
```

It writes to `<runs>/score`: a `Report` per scene, one table, and per held-out camera `<scene>/<camera>.jpg` with the true
middle frame beside ours. The table has our row twice: `ours` as the models draw it, and `ours_clean_room`
(see [Clean-up](#clean-up)); `--no-clean-up` leaves the second one out. `score.py` says what each number means, and who counts as "people": those on the stage, not the bystanders.

### Results

Harmony4D, four cameras in, four others held out, 1280x720, full frame, seed 0; PSNR / SSIM / LPIPS with AlexNet:

| Take | Ours, the 3D scene | Ours, room cleaned by ArtiFixer | StudioRecon, as published |
| --- | --- | --- | --- |
| Sword | 19.00 / 0.768 / 0.322 | 20.67 / 0.793 / 0.261 | 20.14 / 0.648 / 0.206 |
| Karate | 20.59 / 0.797 / 0.229 | 20.87 / 0.815 / 0.180 | 19.90 / 0.688 / 0.160 |
| Grappling | 17.94 / 0.757 / 0.326 | 20.64 / 0.801 / 0.225 | 19.50 / 0.646 / 0.204 |

The same with the room's settings before (cleaned views at weight 0.14, 0.8 L1 + 0.2 SSIM, no LPIPS), on the same generated views and people:

| Take | The 3D scene | Room cleaned by ArtiFixer |
| --- | --- | --- |
| Sword | 18.73 / 0.756 / 0.349 | 20.75 / 0.792 / 0.257 |
| Karate | 20.48 / 0.786 / 0.249 | 21.09 / 0.816 / 0.178 |
| Grappling | 17.74 / 0.742 / 0.350 | 20.50 / 0.798 / 0.225 |

- **The 3D scene is better, the finished picture is level.** The scene gains 0.011 to 0.015 in SSIM and 0.020 to 0.027 in LPIPS on each take. After the clean-up the
  means differ by -0.22 to +0.14 dB, -0.001 to +0.003 in SSIM and 0.000 to 0.004 in LPIPS, less than another seed changes the 3D room. At the authors' camera
  of Sword the finished picture is worse, 22.42 / 0.835 / 0.196 to 21.26 / 0.823 / 0.207. What the new settings improve is what a viewer shows.
- All rows draw nothing nearer than 0.3 m. Without that limit Sword's scene has 18.94 / 0.768 / 0.322, Karate's 19.90 / 0.793 / 0.233 and Grappling's 15.99 / 0.698 / 0.378:
  black Gaussians of the camera's own housing cover the picture of Grappling's rig_08. The limit drops 0 to 14 Gaussians that reach the picture of a camera, and no person.
- The rows of the first table come from the two commands above, all 121 frames, one seed. Grappling and Karate used ViewNeXt answers that were
  rendered before, for the same cameras and captions.
- The column in the middle cleans the final picture, not the 3D scene: that the scene file does not hold.
- The published rows are not a like-for-like test: the paper does not name its held-out cameras, its frames or its LPIPS network.
  On these numbers we are, with the clean-up, ahead in PSNR and SSIM and behind in LPIPS; without it behind in PSNR on Sword and Grappling too.
- A Sword run takes about 16 minutes on an RTX 5090: 8 for the views, 4.5 for `refine`, 2.3 for `room`, 1.5 for the rest; and 2 more to score. LPIPS in the loss
  takes 1.6 of them.

### How the room was chosen

On Sword, never on a held-out camera: a room is built without one of its input cameras (rig_01, rig_06, rig_09) and scored at that camera,
as the 3D room alone, without a clean-up. Mean change against an unrefined room (`--no-refine-room`, 0.8 L1 + 0.2 SSIM, no LPIPS), same camera and seed:

| Room | Rooms | PSNR | SSIM | LPIPS | Training |
| --- | --- | --- | --- | --- | --- |
| refined (`refine`), views weigh 0.7 | 6 | +0.20 ± 0.08 | +0.023 | -0.034 | 20 s, and 140 s in ArtiFixer |
| **refined, and LPIPS in the loss: the default** | 6 | +0.36 ± 0.04 | +0.028 | -0.055 | 120 s, and 140 s in ArtiFixer |
| LPIPS in the loss only | 3 | +0.04 | +0.007 | -0.030 | 120 s |
| ViewNeXt's views cleaned by ArtiFixer first | 3 | +0.02 | 0.000 | -0.006 | 20 s, and a pass over 145 views |
| the default, with ViewNeXt's views cleaned too | 3 | +0.39 | +0.031 | -0.063 | |
| the paper's training: 7,000 steps of one full picture, colour by direction of degree 3 | 3 | +0.32 | +0.026 | -0.036 | 480 s |

Six rooms are three cameras with two seeds, three are one seed; ± is the standard error of the mean. **The same room trained with another seed moves by up to 0.29 dB,
0.005 in SSIM and 0.009 in LPIPS.** Against the default on the same rooms, cleaning ViewNeXt's views gives LPIPS -0.005, within that spread,
and the paper's training gives LPIPS +0.022. Other trials: cleaned views at weight 0.14 help less than at 0.7; raw first frames with the people in them,
as ArtiFixer's references, score like the plates; LPIPS in the people's loss changes nothing in their boxes.

The default against the settings before it (refined too, but cleaned views at weight 0.14, 0.8 L1 + 0.2 SSIM, no LPIPS), seed 0. They were chosen
on Sword and not tuned again for the other takes:

| Left-out input camera | PSNR | SSIM | LPIPS |
| --- | --- | --- | --- |
| Sword rig_01 | 17.08 to 17.48 | 0.746 to 0.760 | 0.439 to 0.391 |
| Sword rig_06 | 18.61 to 18.92 | 0.763 to 0.777 | 0.305 to 0.279 |
| Grappling rig_03 | 16.07 to 16.25 | 0.656 to 0.672 | 0.460 to 0.436 |
| Grappling rig_04 | 16.69 to 16.77 | 0.711 to 0.722 | 0.431 to 0.392 |
| Karate rig_01 | 18.63 to 18.75 | 0.758 to 0.769 | 0.312 to 0.283 |
| Karate rig_03 | 16.91 to 17.25 | 0.701 to 0.723 | 0.371 to 0.326 |

All six are better in all three numbers, on average by 0.24 dB, 0.015 and 0.035. SSIM and LPIPS gain more than another seed changes them (measured on
Sword); the PSNR gain is smaller than that, so it is not a claim.

### People on a body

`--people body` makes the people as the paper does: Gaussians in one rest pose on a fitted body, moved by its skeleton, trained on every frame of every
input camera. It is off by default, because no viewer can show Gaussians on a skeleton yet: it writes no `scene` layer, and only the scorer and Python
draw it. `--held` adds one long straight thing per person, for the swords.

```bash
pixi run -e studiorecon --frozen studiorecon --benchmark benchmarks/public.toml --data <datasets> --scene sword --output-dir <runs> --people body --held
```

The held-out cameras, scored once, four per take, all 121 frames, seed 0, over the same rooms; the people's box, PSNR / SSIM / LPIPS:

| Take | Free Gaussians (default) | On a body | The same, room cleaned: free | On a body |
| --- | --- | --- | --- | --- |
| Sword (`--held`) | 17.51 / 0.613 / 0.298 | 18.34 / 0.657 / 0.233 | 18.52 / 0.640 / 0.266 | 19.51 / 0.687 / 0.200 |
| Karate | 17.61 / 0.606 / 0.269 | 18.23 / 0.656 / 0.198 | 18.01 / 0.619 / 0.256 | 18.67 / 0.669 / 0.186 |
| Grappling | 18.94 / 0.677 / 0.263 | 19.44 / 0.711 / 0.208 | 19.82 / 0.696 / 0.226 | 20.44 / 0.732 / 0.169 |

The full frame changes little, by +0.10, +0.18 and +0.01 dB: most of its error is the room's. One camera of twelve loses in one number: Grappling's rig_02,
0.07 dB in the people's box. Warp-L2 in the people's box, the change from
frame to frame along the true motion, is higher on a body than with free Gaussians, but not higher than the real film's own:

| Take | Free Gaussians | On a body | The real film |
| --- | --- | --- | --- |
| Sword | 0.027 | 0.037 | 0.041 |
| Karate | 0.053 | 0.061 | 0.068 |
| Grappling | 0.046 | 0.048 | 0.053 |

The settings were chosen on Sword without one input camera (rig_01), at that camera, in the box of the two fighters. Rows compare inside one line only:

| | StudioRecon | Here | Measured |
| --- | --- | --- | --- |
| Pull on the poses | 50, against any move between frames | none | with it 17.07 / 0.629 / 0.255, without 17.91 / 0.653 / 0.241: it drags fast people off their place |
| Steps | 10,000 (released code: 5,000) | 3,000 | 10,000: 17.92 / 0.650 / 0.240; 3,000: 17.98 / 0.655 / 0.238 |
| First colour | grey | what the inputs show there | LPIPS 0.012 to 0.015 better at three cameras, PSNR 0.14 to 0.46 dB worse |
| Depth and normals in the loss | no | MoGe-2's, 0.05 each | PSNR +0.05 to +0.22 dB, LPIPS level |
| Things in the hand | no | one straight rod per person | LPIPS 0.004 to 0.016 better, PSNR 0 to +0.15 dB |
| Body | SMPL, from NLF's joints and points | SMPL-X, from mamma's 512 surface points | within 2 px of the landmarks (median) in every camera that the fit uses; 13 to 34 mm from the data set's own bodies, see below |

- In an input camera that is left out the bodies stand 2.4 px off on average, over seven fits on three takes. Three causes, and body shape is not one of them:
  - Clocks: some cameras run up to about a frame early or late (Karate's rig_01 by 0.9, its rig_13 by 0.7 the other way). Against the real frame one step away
    our finished frames gain 1.15 and 0.90 dB there. The data set has no capture times.
  - Camera poses: Grappling's rig_14 and Sword's rig_06 show both fighters 1 to 4 px to one side.
  - The data set's own bodies cannot tell: on Karate and Grappling their soles stand 24 to 70 mm too high against the masks (ours: within about 20 mm), and on Karate
    they miss by 4 to 37 mm sideways (ours: 1 to 7 mm).

  A clock and a small pose correction per camera, estimated from the input cameras, change nothing (2.43 to 2.38 px): the camera that is left out keeps its own error.
- Hair and loose cloth hold 3 to 6 % of the squared error on Sword.
- A body needs two cameras that see the person. One that the nearest camera should see and never shows is left out (`body_fit.denied_by`):
  two far cameras can take two people for one.
- Skin that no input camera sees well has specks. Generated views of each fighter (4DAnyone, 24 per person, weight 0.3 in 30 % of the steps) remove most of
  them: 19.48 / 0.762 / 0.157 to 19.63 / 0.783 / 0.132 at Sword's rig_01, one seed. They are not in the package: part of each face is then invented, and one fighter's
  first set came out wrong.
- `--held` knows one straight thing per person, always in the same hand; its limits were set on Sword. From three cameras, one of the swords pointed the
  wrong way in about 12 of 121 frames.
- Fights on the ground are not tested. mamma's weights and the SMPL-X models must be there; the `mamma` environment has tasks that fetch them.
- Times with four cameras on an RTX 5090: `bodies` 41 to 46 s, `people` 64 to 78 s (free Gaussians: 60 to 71 s), `held` 138 s.

### What differs from the paper

| | StudioRecon | Here |
| --- | --- | --- |
| Generated views | GEN3C, 481 on straight lines between the inputs; the released code cleans each with Difix | ViewNeXt, 145 on one closed loop, cameras fitted afterwards; not cleaned |
| Views half way | 240, cleaned by Difix, weight 0.7 beside 1 to 3 for a generated view | 240, cleaned by ArtiFixer, weight 0.7 beside 0.2 to 0.6 for a generated view |
| Room training | 7,000 steps of one full picture, colour of degree 3, Gaussians are added | 3,500 steps of two pictures, a quarter of their pixels each, one colour from all directions, a fixed number of Gaussians |
| Room, extra | | MoGe-2 depth and normals, an exposure per picture |
| Real pictures of the room | the first frame, people masked | the median of the frames in which nobody covers a pixel |
| Start points | Pi3 | DMap with the known cameras |
| People | Gaussians on a fitted SMPL body, moved by its skeleton; LPIPS in the loss | free 4D Gaussians, joints only place the start; with `--people body` as in the paper, see above |
| Final picture | Difix on every frame, people included | ArtiFixer on the room, the people drawn over it |

**Difix on the finished frames** was tested and left out. On Sword without one input camera (rig_01; room, people
and joints from the other three), at that camera, every 4th of 121 frames; Difix had the nearest input's frame as reference and blended three
earlier outputs along RAFT flow, as in the paper:

| Picture | PSNR / SSIM / LPIPS |
| --- | --- |
| room cleaned by ArtiFixer, people over it (ours) | 17.63 / 0.720 / 0.335 |
| the same through Difix, the paper's settings | 17.55 / 0.701 / 0.326 |
| the same through Difix, the released code's settings | 17.38 / 0.706 / 0.323 |

On the uncleaned render it does what the paper says (LPIPS 0.476 to 0.352), but the cleaned room is better without it. It takes 1.6 s per
frame on an RTX 5090, adds lines to the floor and the walls, and does not repair the people. This is one camera of one take.

## Limits

- Things that people hold or move are not reconstructed, but for `--held`: the people's masks leave them out, and the room's median removes them.
- The room's defaults were first tuned on the held-out cameras of Sword, so its scores flatter us; the benchmark's table says so too.
- Generated views are inventions where no input camera looks; the fitted cameras are weakest there, 2 to 4 px off at an input
  camera whose own picture is not in the fit. The loop does not close: its end lies 3.5 to 5.7 px off its start.
- The views show one moment. The floor that the people hide in the first frame stays unknown.
- The caption is written by hand, one per scene. The pipeline takes any number of input cameras from two on; four and eight were tried.
  ViewNeXt gets the 4 nearest input pictures for each window of 56 views.
- The views are 4 to 9 of 255 darker than the photos. The room learns an exposure per picture, the people do not.
- A room that was trained with the views stays when you ask for `--no-generated-room` later: delete its layer to train it again.
- A scene is one window of frames, 121 in the benchmark; longer takes are not joined.
- The clip keeps no mask of the black border that undistortion leaves: it counts as seen, and in the scores as right.
- A window needs two frames or more.
- The pipeline keeps every person it can place, also bystanders with few joints; the scorer counts those on the stage. On
  Grappling's rig_08 the scorer's masks swap one fighter's id near the end, so its people score covers one fighter.
- Karate's joints lie 36 to 45 mm off the shipped ones as a whole body; the cause is not known.

## Clean-up

`clean_up.clean_view(room, K, world_T_cam, references, caption)` cleans the room for one still camera with ArtiFixer 1.3B
(`recipes/artifixer-src`). It draws the room alone on 25 views from the nearest input camera to that camera, cleans them, and
gives back the last one. The people then go on top, frame by frame: `people + (1 - people's opacity) * room`. They never go
through the model, which takes the scene as still. These pictures go into no training; the cleaned views of the stage `refine` do.
`clean_up.clean_pictures` does the same for your own pictures of the room along a moving path.

- `references` are pictures of the room from the input cameras; the benchmark takes the plates (`apis/benchmark.clean_up_references`).
- The benchmark's clean-up gets the pose and the lens of a held-out camera, never its picture.
- `caption` says in a few sentences what the scene shows; the benchmark reads it from the scene file.
- The model invents what no camera saw, and small writing turns into letters that are not words. Do not measure in a cleaned picture.
- 18 GB of downloads at the first run (weights at fixed commits), and 12 GB of RAM to encode a caption on the CPU.
