#!/usr/bin/env bash
# Usage: run.sh <label> <imu_csv> [calib_json] [bin]   (cam0 only, 900 frames of msd-mgo07-30s)
set -euo pipefail
R=/tmp/simplerecon-ios-web/mono-a
L=$1; IMU=$2; CAL=${3:-$R/data/calib_cam0.json}; BIN=${4:-$R/target-native/release/replay_native}
CFG=$R/monorepo/packages/slam-rs/configs/msdmg_config.json
PROF=${PROFILE:-$R/monorepo/packages/slam-rs/configs/profiles/fast.json}
SLAM_IMU_LOOKAHEAD_MS=${LOOKAHEAD:-0} taskset -c ${CPU:-5} $BIN $CFG $PROF $CAL $IMU $R/data/clip.json $R/data/cam0.u8 900 1 1 ${N:-900} $R/runs/$L.csv 2> $R/runs/$L.log || { tail -5 $R/runs/$L.log; exit 1; }
tail -1 $R/runs/$L.log
pixi run --manifest-path $R/py/pixi.toml python -I $R/harness/evaluate.py $R/runs/$L.csv /mnt/nas/ssd-8tb/scratch/simplerecon-ios-web/replay/msd-mgo07-30s/gt_poses.json --label $L | tee -a $R/runs/results.jsonl
