# viewnext-rerun

Novel-view synthesis with [ViewNeXt](https://huggingface.co/spaces/Journey9ni/ViewNeXt) on a local GPU, with results in Rerun.

- **Studio**: the pinned ViewNeXt Space (`recipes/viewnext-space-src`), served on `127.0.0.1:7871/studio/` with a paste
  button (`runtime/static/paste.js`) and a choice of geometry model (`runtime/static/geometry.js`), without the ZeroGPU
  token and the NSFW classifier.
- **Rerun CLI** (`viewnext-run`): renders a Studio template or your own photos through the service's HTTP API and logs the
  views or video, the camera frustums and the input to Rerun.
- **Low-VRAM route** (`bf16-low-vram`, the default on GPUs under 90 GiB that run MXFP8): exact BF16 DiT streamed from
  contiguous pinned host slabs with phase-exclusive GPU residency (`video_vae`, `MoGe-2`, `token_refiner`, and stream
  slots stay off the GPU at idle) and in-place MLP and low-VRAM attention. Idle VRAM is 0.8 GiB after a fresh start and
  0.9 to 1.2 GiB after work; an 8-photo 6 s 768p video with a new caption peaks near 10.3 GiB, and the overall studio
  worst case is MapAnything with 32 posed views at 17.4 GiB. Set `VIEWNEXT_DIT_ROUTE=mxfp8-low-vram` (opt-in, lossy) for
  MXFP8 DiT + MXFP8 Gemma (~30 % faster on cached video, ~7.3 GiB on 6 s 768p video, 17.4 GiB on 32-view MapAnything,
  ~25 GiB more free host RAM; held-out photo RMSE is +1.8 % on the mean and exceeds 6 % on one public scene, and a 480p
  request with a new caption is about 2 s slower), or `bf16-fast` for the previous resident-block route.

## Run

**System memory: this app needs about 120 GiB of free RAM.** The low-VRAM routes save GPU memory by keeping the weights in
system memory, so a small GPU does not mean that a machine with little RAM is enough. After the first new photo or typed
prompt the app holds about 117 GiB, 105 GiB of it locked; `bf16-fast` needs about the same, and `mxfp8-low-vram` about
25 GiB less. A machine with less may start and then lose the app at the first new photo. These numbers are read from
measurements on one machine with 186 GiB; they are not a tested minimum. `viewnext-start` caps the app at 130 GiB.

```bash
export VIEWNEXT_MODELS=<weights dir>   # default: packages/viewnext-rerun/data/models; the start tasks download what is missing
pixi run -e viewnext-rerun --frozen viewnext-start --wait   # memory-capped user units; Studio at http://127.0.0.1:7871/studio/
pixi run -e viewnext-rerun --frozen viewnext-tailnet        # foreground tailscale serve HTTPS on :7871
pixi run -e viewnext-rerun --frozen viewnext-run --template courtyard-athens --mode image --count 8 --rr-config.save out.rrd
pixi run -e viewnext-rerun --frozen viewnext-run --photos a.jpg b.jpg c.jpg --geometry loopmap --rr-config.save out.rrd
pixi run -e viewnext-rerun --frozen viewnext-stop           # stop the app, watchdog and tailnet units
```

`viewnext-serve` runs the server in the foreground, `viewnext-status` lists the units and URLs, and `viewnext-compare`
scores a run's views against a reference run (PSNR, SSIM, LPIPS and a contact sheet). `viewnext-oneshot <folders> --prompt ...`
renders saved requests (`client.save_request`) in one process without the Studio, one model in memory after the other.

The app and the tailnet share use the same port number, so stop the share before you start the app again
(`viewnext-stop` stops both).

## Several photos: a choice of multi-view model

"Open photos…" takes 2 to 8 photos of one place. A multi-view model finds the cameras and the points; MoGe-2 only
gives the metres and leaves out the sky. One photo uses MoGe-2 alone, so the choice changes nothing there.
"Path through my photos" in step 3 (`runtime/static/photo_path.js`) makes the keyframes from the photos' cameras, in the order
of the shortest way through them; in Images mode, 6 to 16 cameras spread evenly along that path.
"Close the loop" (on by default) starts at the first photo and takes the shortest round trip back to it.

The models belong to `monopriors` (`packages/monoprior`). This package only lists the ones it offers (`GEOMETRY_MODELS` in
`studio.py`); their names, weights, GPU need and abilities come from there, and one adapter (`runtime/multiview.py`) serves
them all. The default is monopriors' own.

| | LoopMap + DMap (`dmap`, default) | LoopMap (`loopmap`) | MapAnything (`mapanything`) |
| --- | --- | --- | --- |
| Camera rotation error, ETH3D photos | 0.06° | 0.14° | 0.97° |
| Camera rotation error, ARKitScenes video frames | 0.34° | 0.24° | 2.5° |
| Depth error with one scale per scene, ETH3D / ARKitScenes | 0.7 % / 6.4 % | 0.7 % / 4.6 % | 4.6 % / 8.0 % |
| Time for 4 / 8 / 30 photos | 0.5 / 0.9 / 4.1 s | 0.3 / 0.6 / 3.1 s | 0.5 / 0.9 / 3.6 s |
| GPU memory for 8 photos | 9.2 GiB | 3.6 GiB | 6.5 GiB, more when free |

Medians over 16 ETH3D sets and 11 ARKitScenes sets of 4 to 38 photos, on an RTX 5090, without MoGe-2 and without the move
to the GPU. `vggt` and `g3t` are not offered: "Make all views agree" sends up to 32 views, for which they need 24 and 21 GiB,
and their cameras are less accurate than LoopMap's.

- **Studio**: the control below "Open photos…" and in step 1 only sets the model for the next photos. To solve the open
  photos again with it, press "Recompute this scene with …", which appears after a switch. Recompute keeps the camera path,
  the added views, hidden photos and all edits made while it runs. Step 1 names the model that made the scene. The browser
  remembers the choice.
- **Projects** keep the model in each photo's header, as a record under the model's id. Opening a project computes nothing, so
  one made with another model stays as it is until you press Recompute.
- **HTTP**: `POST /studio/api/lift_multi` and `/studio/api/lift_posed` take the form field `geometry` (a model's id);
  `GET /studio/api/health` lists the models. **CLI**: `viewnext-run --geometry` with `--photos` (JPEG or PNG) or a template of several photos.
- **LoopMap + DMap** refines LoopMap's cameras by dense matching and bundle adjustment. A photo it cannot link keeps
  LoopMap's camera. Photos that it cannot refine at all (different shapes, too little overlap, all from one spot) get
  LoopMap's own result, and the line under the control says why.
- **Errors** say what is wrong with the photos, or name the model that failed and the reason. The service never runs another model instead.

**Metres.** MapAnything's result is in metres and keeps its size. The others have no unit, so the scene gets one scale: per
photo the median ratio of MoGe-2 depth to the model's depth, then the median over the photos. Rendering does
not use the points: it takes the photos, their cameras and your path, and finds the near depth in the photos itself.

**Points.** They are the model's own depth at every pixel it vouches for, as in monopriors' multi-view app. Edges are left
out, so there are gaps around objects. MoGe-2's points are sharper, but each photo then guesses alone how far an object stands
from the wall: on 5 sets of 8 photos the points of two photos disagreed by 1.3 to 5.3 % (median) and with DMap's depth by 0.4 to
3.2 %. A part of an object can still land on the wall behind, in the app too. Projects that were saved with MoGe-2's points keep
them until you press Recompute.

**"Make all views agree"** solves views whose cameras are known. MapAnything takes the cameras, and its depth is used as it
is. The others take none, so their cameras are fitted to the given ones (one rotation, one scale) and the depths get that
scale. When the cameras hardly move, the scale comes from MoGe-2 on the first view. A view that the model places elsewhere
(over 15 degrees off) is an error. The line beside the button names the model that will do it: the one that made the scene,
or your choice when the scene starts from one photo.

- A project that starts from one photo has no model mark, also when its views were solved together before. The next "Make
  all views agree" on such an old project therefore uses your choice and moves the points of every visible view, although
  MapAnything solved them before. Choose MapAnything first to stay with it.
- Recompute replaces the points of the photos only. An added view keeps the points it has, with the correction from the last
  "Make all views agree". Run that again after a Recompute.

LoopMap's weights (`facebook/loopmap`), which `dmap` and `loopmap` need, are gated: request access on Hugging Face and run `hf auth
login`. The start tasks put all multi-view weights in the shared caches. Without access the studio starts, and only the
models that need them are off.

## Settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `VIEWNEXT_MODELS` | `data/models` | Weights directory (`tools/download.py` fills it) |
| `VIEWNEXT_DATA` | `data/outputs` | Uploads and rendered outputs |
| `VIEWNEXT_EXAMPLES` | none | Folder with your own scenes for the example picker (see below) |
| `VIEWNEXT_PORT` | `7871` | Server port |
| `VIEWNEXT_DIT_ROUTE` | `auto` | `bf16-low-vram` (default < 90 GiB on Blackwell; worst case 17.4 GiB on 32-view MapAnything), `mxfp8-low-vram` (opt-in, lossy; faster video, 17.4 GiB worst case), `bf16-fast`, `bf16-offload` or `bf16-resident` (>= 90 GiB) |
| `VIEWNEXT_OFFLOAD_GIB` | `0` (`21` on `bf16-fast`/`bf16-offload`) | GPU budget for resident DiT blocks on small-GPU routes |
| `VIEWNEXT_GEOMETRY` | `dmap` | Model for several photos when a request names none: `dmap`, `loopmap` or `mapanything` |
| `VIEWNEXT_PRELOAD_CAPTION` | `0` | `1` loads the fast route's caption models at start instead of on the first new photo |
| `VIEWNEXT_MEMORY_MAX` | `130G` | `MemoryMax` of the app unit (`viewnext-start`) |
| `VIEWNEXT_FLOOR_MIB` | `3072` | The watchdog stops the app below this `MemAvailable` |

**Your own examples.** `VIEWNEXT_EXAMPLES` names a folder whose scenes come first in the example picker. It holds
`examples.toml`, with one `[[scene]]` per scene (`id`, `title`, `description`, and if you like `photos`, the number on the card,
and `credit`), and per scene `<id>.viewnext.json` (File > Save project in the studio), a thumbnail `<id>.jpg` and, if you have
one, `<id>.mp4`, a video rendered from the project's path. The service reads the list once, at start; without the video the "Sample" card stays black. Anyone who can open the
studio can open these scenes.

`src/spaces` stands in for Hugging Face's `spaces` package: the Space's `app.py` imports it first, and locally its
`GPU` decorator only has to run the function.

## Tests

`pixi run -e viewnext-rerun-dev --frozen gate`. The golden tier renders `single-photo-image` (seed 0) on the GPU and
requires every view to match, pixel for pixel, the views in `$VIEWNEXT_GOLDEN_REF`: the `.rrd` that `viewnext-run` saved
for an accepted render of that example, e.g.

```bash
pixi run -e viewnext-rerun --frozen viewnext-run --template courtyard-athens --mode image --count 8 --seed 0 --rr-config.save golden.rrd
VIEWNEXT_GOLDEN_REF=$PWD/golden.rrd pixi run -e viewnext-rerun-dev --frozen tests-golden
```

A second golden test compares the geometry of the `church-nave` photos with each offered model: points, cameras and scale. A
request without a choice must give the default model's reference. LoopMap and MapAnything must match bit for bit, DMap's solver
within a small tolerance. MapAnything's bits depend on the cuDNN version, so a new one needs a new reference.
`VIEWNEXT_GOLDEN_URL` runs both tests against a service that already runs, which the GPU needs when there is no room for a second one:

```bash
for model in dmap loopmap mapanything; do
  pixi run -e viewnext-rerun --frozen viewnext-run --template church-nave --geometry $model --count 6 --rr-config.save golden/$model.rrd
done
VIEWNEXT_GOLDEN_URL=http://127.0.0.1:7871 VIEWNEXT_GOLDEN_GEOMETRY=$PWD/golden pixi run -e viewnext-rerun-dev --frozen tests-golden
```

The studio scripts have their own tests in `tests/js`; `tests/test_studio_scripts.py` runs them on Node and checks every
element and `pctool` member they use against the pinned Space, so `gate` covers them.

The views are JPEGs from the server, stored unchanged in the `.rrd` (`/world/targets/view_NN/pinhole`); a new
reference is needed only when a change is meant to alter the render.
