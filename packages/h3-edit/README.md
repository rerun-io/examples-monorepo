# h3-edit

Make a video wider or taller with MiniMax H3 (`packages/minimax-h3`), without ComfyUI. H3 draws what the camera did not see;
the source keeps its own pixels and its sound.

```bash
pixi run -e h3-edit --frozen h3-outpaint clip.mp4 --shape 16:9
pixi run -e h3-edit --frozen h3-edit-app      # the same in the browser
```

Paths are relative to `packages/h3-edit`. The first run downloads up to 94 GB of weights to `$H3_MODELS`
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
