# Mono replay gates

Run these commands from `packages/slam-rs` in the slam-rs Pixi environment.
Each wrapper accepts `--help`. Outputs go under `--out`. The CLI streams one
camera with one thread and global BA disabled.

- `gates/arkitscenes.sh` runs the 36 cuts with `--set all --cuts 0,5,15 --gate all`.
  Use `--set test --cuts 0 --jobs 1 --gate G7,G8,G4` for serial CPU measurements.
  Pass the CPU result directory as `--cpu` for the corresponding GPU run.
- `gates/euroc_tumvi.sh` runs G6 with `--window 1` and G6b with `--window 0.5`.
  It uses the fast rig profile. To check the handheld settings on a rig, replay
  a mono clip with `slam-rs replay --config configs/mono_phone_config.json`.
- `gates/macmini.sh` runs G9 on CPU and G10 on Metal.
- `gates/G1.py` compares SHA-256 hashes of the 14 stereo CSVs from two full runs.

Phone scores compare camera 0 to ARKit, with one rigid alignment across all
published poses including restarts. The G0 comparison uses the separate legacy
binary and its inputs from the reference corpus. No reference pose enters VIO.
