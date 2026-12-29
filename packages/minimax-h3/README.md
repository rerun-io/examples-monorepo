# minimax-h3

[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) on one 32 GB GPU, for the tools in this repository that draw video
with it. It has no app and no command of its own. The transformer and the VAE are `diffusers`'
own classes; this package makes them fit and gives them one loop.

```python
h3 = H3(h3_files("fl2va"), [Lora(lora_path(FL2V_TURBO))])
prompt = h3.read("A bus drives through a street.", [first_frame])
noise = Noise.draw(torch.Generator().manual_seed(1), frames=90, height=44, width=82)   # in latent cells of 16 px
video, sound = denoise(h3.transformer, prompt, [], 90, noise, euler(Schedule.linear(4, 6.0)), Known(latents, keep))
with h3.vae.on_gpu():
    frames = torch.cat(list(h3.vae.decode(video)))
```

| Module | Holds |
|---|---|
| `layout` | Where every token sits. References, keyframes, history and a part of the canvas are all one thing: a `Condition` with a place and a time. |
| `sampler` | Schedules, and samplers as lists of weights: `euler`, `res_multistep`, `er_sde`. |
| `denoise` | The loop. `Known` cells of the target keep their values. |
| `vae` | Videos of any length, 17 frames at a time. |
| `weights`, `layers` | From the published files to 21 GB in RAM; `trtkit.streaming` brings the blocks to the GPU, 2 GB at a time. |
| `model`, `download` | Everything together; pinned commits. |

## What to know

- **Two transformers.** `fl2va` (text and keyframes) and `ref2va` (references) have the same names and shapes. The first use of one
  writes a prepared file of 21 GB into `~/.cache/minimax-h3` (about 2 minutes) from its 66 GB of shards in `$H3_MODELS`.
- **One prepared file for all LoRAs and step counts.** LoRAs stay beside the 8-bit weights: a merge into bf16 loses part of a weak
  one. The AdaLN projections are in low rank, which holds for every time.
- **Lengths** are 17n + 5 frames: 22, 39, 56, 73, 90, 107, 124. A video that goes on must start at a multiple of 17.
- **Sound** is drawn with the picture, because the model draws both, but nothing here decodes it.
- `diffusers` is pinned: `layout`, `model` and `weights` import private names of 0.43.
