# photo-spin

One photo of a person becomes a turntable video: the person stays frozen in the pose of the photo and turns once. A mask
for every frame comes with it, for 3D reconstruction. The video model is [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)
with a 4-step LoRA, run through [`minimax-h3`](../minimax-h3/).

```bash
pixi run -e photo-spin photo-spin-app                                 # drop a photo, switch on the parts, watch them in Rerun
pixi run -e photo-spin photo-spin person.jpg                          # the CLI, same run: all four parts
pixi run -e photo-spin photo-spin person.jpg --no-scene               # without 3D
pixi run -e photo-spin photo-spin person.jpg --no-video --no-masks --no-scene    # only the cut-out
```

The first start downloads 95 GB of weights into `packages/minimax-h3/data/models`, or into `$H3_MODELS`. The first video also
writes a prepared 21 GB transformer into `~/.cache/minimax-h3`; other tools on `minimax-h3` use the same files. LoopMap's weights for the 3D step (`facebook/loopmap`) are gated:
request access on Hugging Face and run `hf auth login`.

## The four parts

| Switch | Does | Files |
|---|---|---|
| `--cut-out` | BiRefNet cuts the person out of the photo. | `<name>-cut-out.png` |
| `--video` | H3 draws 124 frames at 24 fps, 768x1344 or 1344x768, in four steps, from the person on plain grey, or from the photo itself without `--cut-out`. | `<name>-seed<n>.mp4` |
| `--masks` | BiRefNet cuts the person out of every frame. Needs a video. | `...-cut-out.mp4` (on white), `...-rgba.zip` (PNGs with transparency) |
| `--scene` | Cameras, depth and points from the masked frames, with monoprior's multi-view model (LoopMap, refined by DMap). Needs the masks. | `...-3d.rrd` |

A switch turns on what it needs. The app runs a part once for the same photo, seed and settings, for as long as the page is
open. In 3D, a person who turns in front of a still camera is the same as a camera that circles a still person.

## What to know

- **The unseen side is a guess.** Another seed gives another guess, and can also turn the other way.
- **Some videos zoom in, get a dark studio behind the person, or make no clean turn.** Of 9 test videos, 3 had the zoom or the studio, and
  5 made one clean turn. Try another seed.
- **The speed of the turn is not constant.** Use the camera of a frame, not `360 * i / 124`.
- **The focal length of the cameras is weakly determined.** Do not use it as a calibration.
- **Loose hair and extreme poses are weak:** the person can change while turning. The 3D part is then wrong too.
- **Uploads and results stay on the disk** (Gradio's temporary folder and `data/app-runs`): the app deletes nothing.
- **RAM:** each open page keeps its last three videos, up to 0.5 GB each until their 3D part is done, until about an hour after it is closed.
- The video needs 19 GB of free GPU memory, and the process keeps about 60 GB of RAM: all its weights stay there, and
  `trtkit.streaming` brings them to the GPU block by block.
