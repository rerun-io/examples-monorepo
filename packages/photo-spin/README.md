# photo-spin

One photo of a person becomes a turntable video: the person stays frozen in the pose of the photo and turns once. A mask
for every frame comes with it, for 3D reconstruction. The video model is [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)
with a 4-step LoRA, run through [`minimax-h3`](../minimax-h3/). The video follows a 3D body of the person
([SAM 3D Body](https://github.com/facebookresearch/sam-3d-body)) that turns once: see "The 3D body" below.

```bash
pixi run -e photo-spin photo-spin-app                                 # drop a photo, switch on the parts, watch them in Rerun
pixi run -e photo-spin photo-spin person.jpg                          # the CLI, same run: all four parts
pixi run -e photo-spin photo-spin person.jpg --no-scene               # without 3D
pixi run -e photo-spin photo-spin person.jpg --no-follow-body         # the video model alone decides how the person turns
pixi run -e photo-spin photo-spin person.jpg --no-video --no-masks --no-scene    # only the cut-out
```

The first start downloads 109 GB of weights into `packages/minimax-h3/data/models`, or into `$H3_MODELS`. The first video also
writes a prepared 21 GB transformer into `~/.cache/minimax-h3`; other tools on `minimax-h3` use the same files. LoopMap's
weights for the 3D step (`facebook/loopmap`) are gated: request access on Hugging Face and run `hf auth login`. The same holds
for SAM 3D Body (`facebook/sam-3d-body-dinov3`, 2.8 GB, downloaded by the first video); without it the video is made without a
3D body.

## The four parts

| Switch | Does | Files |
|---|---|---|
| `--cut-out` | BiRefNet cuts the person out of the photo. | `<name>-cut-out.png` |
| `--video` | H3 draws 124 frames at 24 fps, 768x1344 or 1344x768, in four steps, from the person on plain grey, or from the photo itself without `--cut-out`. | `<name>-seed<n>.mp4` |
| `--masks` | BiRefNet cuts the person out of every frame. Needs a video. | `...-cut-out.mp4` (on white), `...-rgba.zip` (PNGs with transparency) |
| `--scene` | Cameras, depth and points from the masked frames, with monoprior's multi-view model (LoopMap, refined by DMap). Needs the masks. | `...-3d.rrd` |

A switch turns on what it needs. The app runs a part once for the same photo, seed and settings, for as long as the page is
open. In 3D, a person who turns in front of a still camera is the same as a camera that circles a still person.

## The 3D body

The video model alone often turns the person twice, the other way, or not evenly. So by default it follows a body
(`--follow-body`, in the app "Follow a 3D body (depth + pose)"):

1. SAM 3D Body fits a body to the cut-out person (`photo_spin.body`).
2. It turns once, 360 degrees at constant speed, as a depth video and as a skeleton (`photo_spin.turntable`).
3. H3 follows both through the control branch
   [MiniMax-H3-Fun-Controlnet-Union-2.0](https://huggingface.co/alibaba-pai/MiniMax-H3-Fun-Controlnet-Union-2.0)
   (`photo_spin.control`), each at strength 0.5 and only in the first of the four steps. That step decides the turn. More
   strength draws a turntable and a dark studio; more steps pull hair and clothes towards the bare body.

The video is made without it, and the run says so in one line, when the cut-out is off, when the body does not fit the photo
(under 85 % of the body or 90 % of its joints on the person: often a close portrait), or when the weights are not there.

On three photos with three seeds each, 9 of 9 videos made one clean turn. Without the body it was 5 of 9, and 3 of 9 zoomed in or got
a dark studio behind the person; so the line also says that the video may zoom or turn unevenly.

- It adds about 75 s to the first video of a photo, most of it for the encoding of the two videos, and 8 s to the next seeds.
- **A hand that holds a foot can let go** in the views that the photo does not show: the body does not know about the hold.
  Switch the body off for such poses.
- **Legs that the photo cuts off are drawn**, with shoes that differ from seed to seed.

## What to know

- **The unseen side is a guess.** Another seed gives another guess.
- **The speed of the turn is not constant.** Use the camera of a frame, not `360 * i / 124`.
- **The focal length of the cameras is weakly determined.** Do not use it as a calibration.
- **Loose hair and extreme poses are weak:** the person can change while turning. The 3D part is then wrong too.
- **Uploads and results stay on the disk** (Gradio's temporary folder and `data/app-runs`): the app deletes nothing.
- **RAM:** each open page keeps its last three videos, up to 0.5 GB each until their 3D part is done, until about an hour after it is closed.
- The video needs 27 GB of free GPU memory (19 GB without the 3D body), and the process keeps about 80 GB of RAM (60 GB
  without it): all its weights stay there, and `trtkit.streaming` brings them to the GPU block by block.
