# mono_eval: monocular-inertial replay harness (ground truth used here only)

The estimator never reads ground truth; `evaluate.py` does, after the run.

    R=/tmp/simplerecon-ios-web/mono-a          # data/, runs/, py/pixi.toml (python, numpy, scipy, pillow)
    B=/mnt/nas/ssd-8tb/scratch/simplerecon-ios-web/replay/msd-mgo07-30s
    P="pixi run --manifest-path $R/py/pixi.toml python -I prep.py"
    $P frames $B $R/data/cam0.u8 $R/data/clip.json                 # JPEG bundle -> gray u8 + clip.json
    $P imu $B $R/data/imu_B.csv --rate 60 --jitter-ms 3 --offset-ms 25 [--avg] [--seed S]
    $P calib calib_cam0.json out.json [--fscale 1.03] [--noise-scale 4]
    LOOKAHEAD=40 PROFILE=../../configs/profiles/mono-phone.json ./run.sh <label> <imu.csv> [calib.json] [replay_native]

`run.sh` replays cam0 through `replay_native` (crates/slam-rs-web) and prints one JSON line:
time to first Tracking (and relative to GT motion start, 5 cm/s), tracking fraction after
init, ATE RMSE after SE(3) and Sim(3) alignment, Sim(3) scale, Sim(3) scale per 5 s window.
`replay_node.mjs` is the same replay through the wasm-bindgen package (node).
`SLAM_IMU_LOOKAHEAD_MS` (LOOKAHEAD) feeds IMU up to that far past each frame, as a live page has it.
