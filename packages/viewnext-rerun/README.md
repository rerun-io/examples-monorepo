# viewnext-rerun

Novel-view synthesis with [ViewNeXt](https://huggingface.co/spaces/Journey9ni/ViewNeXt) on a local GPU, with results in Rerun.

- **Studio**: the pinned ViewNeXt Space (`recipes/viewnext-space-src`), served unchanged on `127.0.0.1:7871/studio/`
  with a paste button (`runtime/static/paste.js`), without the ZeroGPU token and the NSFW classifier.
- **Rerun CLI** (`viewnext-run`): renders a Studio template through the service's HTTP API and logs the views or video,
  the camera frustums and the input to Rerun.
- **Fast route** (`bf16-fast`, the default on GPUs under 90 GiB that run MXFP8): the exact BF16 DiT with the blocks
  that do not fit streamed from pinned host memory, an MXFP8 video VAE, and the caption models swapped in on demand.

## Run

```bash
export VIEWNEXT_MODELS=<weights dir>   # default: packages/viewnext-rerun/data/models; the start tasks download what is missing
pixi run -e viewnext-rerun --frozen viewnext-start --wait   # memory-capped user units; Studio at http://127.0.0.1:7871/studio/
pixi run -e viewnext-rerun --frozen viewnext-tailnet        # foreground tailscale serve HTTPS on :7871
pixi run -e viewnext-rerun --frozen viewnext-run --template courtyard-athens --mode image --count 8 --rr-config.save out.rrd
pixi run -e viewnext-rerun --frozen viewnext-stop           # stop the app, watchdog and tailnet units
```

`viewnext-serve` runs the server in the foreground, `viewnext-status` lists the units and URLs, and `viewnext-compare`
scores a run's views against a reference run (PSNR, SSIM, LPIPS and a contact sheet).

## Settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `VIEWNEXT_MODELS` | `data/models` | Weights directory (`tools/download.py` fills it) |
| `VIEWNEXT_DATA` | `data/outputs` | Uploads and rendered outputs |
| `VIEWNEXT_PORT` | `7871` | Server port |
| `VIEWNEXT_DIT_ROUTE` | `auto` | `bf16-fast`, `bf16-offload` (the upstream baseline) or `bf16-resident` (90 GiB or more) |
| `VIEWNEXT_OFFLOAD_GIB` | `21` | GPU budget for resident DiT blocks on `bf16-fast` and `bf16-offload` |
| `VIEWNEXT_PRELOAD_CAPTION` | `0` | `1` loads the fast route's caption models at start instead of on the first new photo |
| `VIEWNEXT_MEMORY_MAX` | `130G` | `MemoryMax` of the app unit (`viewnext-start`) |
| `VIEWNEXT_FLOOR_MIB` | `3072` | The watchdog stops the app below this `MemAvailable` |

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

The views are JPEGs from the server, stored unchanged in the `.rrd` (`/world/targets/view_NN/pinhole`); a new
reference is needed only when a change is meant to alter the render.
