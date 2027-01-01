# h3-edit

Two video tools on MiniMax H3 (`packages/minimax-h3`), without ComfyUI:

- **Outpaint**: make a video wider or taller. H3 draws what the camera did not see.
- **Remove**: take a masked person out of a video. H3 draws what is behind.

```bash
pixi run -e h3-edit --frozen h3-outpaint clip.mp4 --shape 16:9
pixi run -e h3-edit --frozen h3-remove clip.mp4 --mask mask.mp4                      # white where the person is
pixi run -e h3-edit --frozen h3-remove clip.mp4 --people layer.rrd --camera rig_01/cam_00 --person 1   # posekit's people_masks
pixi run -e h3-edit --frozen h3-remove clip.mp4 --mask mask.mp4 --shadow             # moving camera: the hard shadow too (experimental)
pixi run -e h3-edit --frozen h3-edit-app                     # outpainting in the browser
```

Paths are relative to `packages/h3-edit`. The first run of a tool downloads up to 94 GB of weights to `$H3_MODELS`
(default `packages/minimax-h3/data/models`) and prepares a 21 GB file in `~/.cache/minimax-h3`.
Loading needs 90 GB of free RAM; a run needs 26 GB of free GPU memory.

## How outpainting works

1. The source goes into a larger canvas. H3's FL2VA transformer draws the canvas, but the cells of the source keep their
   clean latents in every step.
2. A long video is drawn in windows of 56 to 107 frames. Each window keeps at least the last 22 frames of the one before.
3. The border gets the tone of the source: H3's copy of the source is compared with the source at the same pixels.
4. The source's own pixels go on top, with a fade of 16 drawn pixels at the seam.
5. The file is H.264 (CRF 14) with AAC sound: picture and sound of the source are encoded again, not copied bit by bit.

`--quality fast` draws in 4 steps with a LoRA, `fine` in 20 steps without it.

## How removal works

**A camera that stands still** needs no model for what it saw at another time (`plate.py`, CPU only):

1. The clean plate is the median of the frames in which the person is away. A second pass leaves their shadows out.
2. The plate fills the mask, in the light of each frame. Near the person, pixels that are darker than the plate in the same
   colour are shadow, and the plate replaces them too, with soft edges.
3. H3 draws only what hardly any frame shows (fewer than 5 of up to 150 frames), if that is more than a speck. So a clip of less than
   5 frames always needs H3.

**A camera that moves** (`remove.py`):

1. The mask grows by 5 pixels of the picture that H3 draws (15 pixels of a 4K video, which is drawn smaller), and the person turns pure green.
2. H3's Ref2VA transformer with akatz-ai's person-remover LoRA draws windows of 22 frames. A later window sees the last
   18 finished frames.
3. Only the pixels in the grown mask change. A window without the person is a copy. Shadows stay, unless the mask covers them or `--shadow` finds them.

**`--shadow` (experimental, for a camera that moves)** adds the person's shadow on the ground to the mask (`shadow.py`). SAM 3 finds
all shadows; the tool keeps those that start at the feet and point the same way through the clip, and fills short gaps from the
frames around them. It also draws the ground right at the shoes again. Three clips were tried:

| Clip | Shadow | Result |
|---|---|---|
| Tennis court, shadows of trees beside it | hard, long | gone; a faint band stays in some frames |
| Hiker on stones | hard, dark | gone |
| Person with a stroller in the shade | soft | SAM 3 does not find it; a dark patch and the shadow on the wall stay |

So use it in sunlight. The first use downloads SAM 3 (`facebook/sam3`, about 7 GB) from Hugging Face.

`--view` overrides the check for a fixed camera. People who are not chosen keep their pixels. What a person carries stays,
unless the mask covers it. As with outpainting, the file is encoded again: H.264 (CRF 14) and AAC sound.

## Limits

- The drawn border drifts over a long clip, because each window goes on from the one before. Measured on a 15 second clip
  (357 frames, 4 steps) from the first frames to the last, against the real picture:

  | Frames per step | Windows | Tone (of 255) | Large contrast | Fine detail | Time (RTX 5090) |
  |---|---|---|---|---|---|
  | 34 | 9 | 12 to 15 darker | +9 % | +30 % | 369 s |
  | 85 (default) | 4 | 4 to 5 darker | +3 % | +24 % | 223 s |

  On a clip whose camera pans (360 frames, 4 windows) the border is 16 levels brighter than the real picture in the first
  window and 4 darker in the last. Part of that is other content: H3 draws its own version of what the camera sees later.
- H3 can add things that were not there: a person who walks by, a lamp post, a bag where the source shows a yellow edge.
  Look at the result before you use it.
- At most 1500 frames, and 12 GB of decoded frames (80 seconds of 1080p, 16 seconds of 4K).
- The result has a constant frame rate, the mean of the source's. If the rate of the source varies, picture and sound move apart in
  the middle of the clip: by seconds, if it varies much (one half at 10 fps, the other at 50).
- The result has at most 36 megapixels, a little more than 8K.

## Files that the app keeps

- **Results** go to `~/h3-edit-results` (`--results` changes it), one folder per run. New folders are private (mode 700). The app
  never deletes a result.
- **Uploads**, and the copies of videos that the page shows, go to `~/.cache/h3-edit-app`, which belongs to
  this app alone. The app deletes them 24 hours after their last run; it looks every 10 minutes, and at every start for what an earlier
  app left. While the app is off, nothing is deleted.

## Shared GPU

Set `$H3_GPU_LOCK` to a lock file, and each window waits for its turn there. Between windows the models are in RAM.
The app writes `running` or `idle` to `$H3_APP_STATE`, and frees the RAM ten minutes after its last run.
