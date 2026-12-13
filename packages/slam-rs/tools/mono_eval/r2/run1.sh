#!/usr/bin/env bash
# run1.sh <tag> <label> <clip> <frames> <imu> <calib> <gt|STATIC|NONE> <profile>: native replay with BIN (default r2 target) + ev.py line
set -uo pipefail
R=/tmp/simplerecon-ios-web/mono-r2/eval; C=/tmp/simplerecon-ios-web/mono-r2/monorepo/packages/slam-rs/configs
TAG=$1 L=$2 CLIP=$3 FR=$4 IMU=$5 CAL=$6 GT=$7 PROF=$8
BIN=${BIN:-/tmp/simplerecon-ios-web/mono-r2/target/release/replay_native}; O=$R/runs/$TAG; mkdir -p $O
N=$(python3 -c "import json;print(len(json.load(open('$CLIP'))['frame_t_ns']))")
T0=$(python3 -c "import json;print(json.load(open('$CLIP'))['frame_t_ns'][0])")
SLAM_IMU_LOOKAHEAD_MS=40 $BIN $C/msdmg_config.json $C/profiles/$PROF.json $CAL $IMU $CLIP $FR $N 1 1 $N $O/$L.csv 2> $O/$L.log
pixi run --manifest-path /tmp/simplerecon-ios-web/mono-eval-a/py/pixi.toml python -I $R/tools/ev.py $O/$L.csv $GT --label $L --t0-ns $T0 --extra $TAG
