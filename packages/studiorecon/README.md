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
| joints | `joints.write_joints(folder, segment)` / `read_joints(local, clip) -> Joints` | `clip`, `people_masks` | `joints` |
| views | `generated_room.build_generated_room(folder, segment, stands, caption, seed)` | `clip`, `people_masks`, positions of all cameras | `generated_room` |
| refine | `room.refine_room(folder, segment, config, seed, caption)` | `clip`, `people_masks`, `generated_room` | `refined_room` + checkpoint of the half-trained room |
| room | `room.build_room(folder, segment, config, seed)` | `clip`, `people_masks`, `generated_room`, `refined_room` + checkpoint | `room` + checkpoint |
| people | `people.build_people(folder, segment, window, frames, config, seed)` | `clip`, `people_masks`, `joints` | `people_wNNN` + checkpoint |
| scene | `scene.join_models(room, people) -> TrainedClip`, `scene.build_scene(folder, segment, window, frames)` | both checkpoints | `scene_wNNN` |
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
   cleaned views beside plates and generated views, at weight 0.14: the paper's 0.7 where its real pictures weigh 5. What ArtiFixer
   drew as a person is left out. The people are trained afterwards, on the videos alone. Each stage is a process that can have its own hold
   of a shared GPU. `--no-refine-room` trains the room in one go without them.

**Memory:** ViewNeXt needs about 110 GB of RAM while it loads and about 8 GB of GPU memory; the stage `views` takes about 7 minutes, most of
it to load: with eight cameras at 4:3 (960x720) 414 s on an RTX 5090, 128 s of them the render, and 77 GB at the peak of the process. `refine` took
209 s there and `room` 97 s. A `views` that is stopped after the render goes on from the answer; `refine` and `room` start anew. The first run downloads its weights (`VIEWNEXT_MODELS`). `--no-generated-room` trains the room on the plates alone.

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

On an earlier loop of 145 views on Sword, median shift against the input picture of the same camera, 1280x720 pixels:

| View, input camera | asked | fitted without that picture | fitted | best pose for this view |
| --- | --- | --- | --- | --- |
| 0, rig_08 | 0.5 | 4.1 | 0.2 | 0.2 |
| 46, rig_01 | 4.2 | 2.5 | 1.4 | 1.2 |
| 81, rig_06 | 3.9 | 2.0 | 1.3 | 0.8 |
| 88, rig_09 | 7.7 | 2.6 | 2.2 | 2.1 |
| 144, rig_08 | 6.7 | 3.5 | 2.9 | 2.4 |

The last column is the part that no camera can repair: there the generator invented another room. A fit needs input pictures
along the loop; without one within about 100 degrees it may be worse than the asked camera (view 0).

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

| Take | Ours | Ours, room cleaned by ArtiFixer | StudioRecon, as published |
| --- | --- | --- | --- |
| Sword | 18.42 / 0.756 / 0.353 | 20.81 / 0.792 / 0.257 | 20.14 / 0.648 / 0.206 |
| Sword, `--no-refine-room` | 18.31 / 0.746 / 0.375 | 20.74 / 0.790 / 0.264 | |
| Karate | 19.23 / 0.766 / 0.279 | 20.76 / 0.811 / 0.182 | 19.90 / 0.688 / 0.160 |
| Grappling | 16.92 / 0.714 / 0.381 | 20.29 / 0.790 / 0.233 | 19.50 / 0.646 / 0.204 |

- The two Sword rows share generated views and people and differ in the stage `refine` only; one seed. PSNR rises at three of the four held-out
  cameras and falls at rig_17 (16.93 to 16.51); SSIM and LPIPS are better at all four. Karate and Grappling were scored before the stage
  existed, so their rows are without it.
- All rows come from the two commands above, all 121 frames. Karate and Grappling used ViewNeXt answers that were rendered before,
  for the same cameras and captions.
- The column in the middle cleans the final picture, not the 3D scene: that the scene file does not hold.
- The published rows are not a like-for-like test: the paper does not name its held-out cameras, its frames or its LPIPS network.
  On these numbers we are, with the clean-up, ahead in PSNR and SSIM and behind in LPIPS; without it behind in PSNR too.
- A Sword run takes about 15 minutes on an RTX 5090: 7 for the views, 4 for `refine`, 1.5 for `room`, 2 for the rest; and 2.5 more to score.

## Limits

- Things that people hold or move are not reconstructed: the people's masks leave them out, and the room's median removes them.
- The room's defaults were first tuned on the held-out cameras of Sword, so its scores flatter us; the benchmark's table says so too.
- Generated views are inventions where no input camera looks; the fitted cameras are weakest there, 2 to 4 px off at an input
  camera whose own picture is not in the fit. The loop does not close: its end lies 3.5 to 5.7 px off its start.
- The views show one moment. The floor that the people hide in the first frame stays unknown.
- The caption is written by hand, one per scene. ViewNeXt takes at most 8 input cameras, and looks at the nearest four for each part of its video.
- The views are 4 to 9 of 255 darker than the photos. The room learns an exposure per picture, the people do not.
- A room that was trained with the views stays when you ask for `--no-generated-room` later: delete its layer to train it again.
- A scene is one window of frames, 121 in the benchmark; longer takes are not joined.
- The clip keeps no mask of the black border that undistortion leaves: it counts as seen, and in the scores as right.
- A window needs two frames or more.
- The pipeline keeps every person it can place, also bystanders with few joints; the scorer counts those on the stage. On
  Grappling's rig_08 the scorer's masks swap one fighter's id near the end, so its people score covers one fighter.
- Karate's joints lie 36 to 45 mm off the shipped ones as a whole body; the cause is not known.
- The refinement brings little: 0.1 dB on Sword, where cleaning the final picture brings 2.4 dB more. An earlier trial of training on cleaned
  views scored 17.6 dB; its code and settings were not kept. This one adds the views half way and trusts them little (0.14 of a plate).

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
