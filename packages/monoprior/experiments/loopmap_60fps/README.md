# LoopMap at 60 FPS: stopped experiment (December 2026)

Goal: live LoopMap at 60 FPS on an RTX 5090, with at most 5 % loss against a live baseline
(`LoopMapLiveStreamer`, window 8, 4 loops, 512 px, 2.57 FPS).

Result: 60.8 to 61.3 FPS over three 3,600-frame runs, p95 16.48 to 16.70 ms. **The accuracy target was missed**:
15 of 28 public and 8 of 11 hidden metrics were within 5 %. On the hidden ARKitScenes clip, ATE was 44 % worse,
RPE translation 56 % worse and RPE rotation 31 % worse. Both versions fail on the hidden TUM-VI clip.
This branch is kept only to repeat the work. It is not meant to be merged.

## Contents
- `monopriors/models/multiview/loopmap_{live,kv,trt}.py`: the baseline streamer, a rejected KV cache version, and the
  TensorRT streamer (one loop, window 5, 320 px, FP8 with BF16 attention).
- `eval/`: evaluation and timing. The scripts check their own SHA256 values, so do not edit them without updating those.
- `train/distill_loopmap.py`: teacher-student training with FP8 rounding.
- `runs/`: baselines, the four training runs that lead to the final model, and the final results.
- `LOG.md`: experiments, kept and rejected.

## Repeat it
The trained weights and the TensorRT engines were deleted. The gated `facebook/loopmap` weights and the catalog datasets in
the manifests are needed again. The K1 clip was a local scratch recording and may be gone.
1. Train in this order: `runs/train_1_clean_s1.json`, `train_2`, `train_3`, `train_4`. The `args` block of each file holds
   every option; `resume_checkpoint` names the run before it. Each run takes at most 22 minutes.
2. Calibrate, evaluate and time with `eval/bench_loopmap_trt.py`. The `settings` block of `runs/final_*.json` holds every
   option. The default paths point to the deleted scratch folder: pass `--manifest`, `--weights-path`,
   `--calibration-path`, `--cache-dir` and `--out-json`.

The commit that produced the final numbers is `eb335d1c4`.
