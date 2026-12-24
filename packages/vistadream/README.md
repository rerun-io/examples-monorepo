# vistadream

One photo becomes a 3D Gaussian scene ([VistaDream](https://github.com/WHU-USI3DV/VistaDream)), shown in Rerun. FLUX Fill
paints a border around the photo, MoGe estimates depth, and FLUX fills the holes that show from new views.

```bash
pixi run -e vistadream vistadream-gradio-app                                 # upload a photo, explore the splats
pixi run -e vistadream vistadream-gradio-app --gpu-lock /tmp/gpu-5090.lock   # shared GPU: hold the lock around each run only
pixi run -e vistadream vistadream-example                                    # the CLI on the office photo
```

The app and the CLI (`tools/run_single_img.py`) run the same `SingleImagePipeline`. Its stages, on an RTX 5090 at 512 px with
the office photo:

| `--stage` | Adds | Time | Peak VRAM |
|---|---|---|---|
| `no-outpaint` | the photo's own splats | 6 s | 3 GB |
| `outpaint` | a painted border | about 25 s | 25 GB |
| `coarse` | filled holes, up to `--n-frames` views | about 95 s for 4 views, 15 s for each more | 25 GB |

`black-forest-labs/FLUX.1-Fill-dev` is gated: accept its terms on Hugging Face and log in before you use a stage that paints.

The recording runs on a real-time clock (`elapsed`) and changes its layout with each part of the run: FLUX painting the border
(what the sampler holds, where it is heading, what changed, noise left), the first splats, each view from holes to splats, and
the finished scene with a camera flight that loops on its own clock (`flight`).

The scene is one photo deep. It looks right from near the photo's camera; from the side there are holes and stretched
surfaces. Sky has no depth, so it stands as a backdrop behind the scene.
