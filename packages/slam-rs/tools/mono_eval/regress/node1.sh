#!/usr/bin/env bash
# node1.sh <label> <clipkey> <imu> <calib> <gt> : wasm (node) replay, same inputs as run1.sh, metrics
H=/tmp/simplerecon-ios-web/mono-harden; E=/tmp/simplerecon-ios-web/mono-eval-a; C=/tmp/simplerecon-ios-web/mono-final/monorepo/packages/slam-rs/configs
L=$1 K=$2 IMU=$3 CAL=$4 GT=$5; mkdir -p $H/runs/node
case $GT in M07) GT=/mnt/nas/ssd-8tb/scratch/simplerecon-ios-web/replay/msd-mgo07-30s/gt_poses.json;; M01) GT=$E/heldout/MGO01/gt.json;; esac
N=$(python3 -c "import json;print(len(json.load(open('$E/data/clip_$K.json'))['frame_t_ns']))")
SLAM_IMU_LOOKAHEAD_MS=40 pixi run --manifest-path /tmp/simplerecon-ios-web/E5-slam-rs/pixi.toml node $H/tools/replay_node.mjs $C/msdmg_config.json $C/profiles/mono-phone.json $H/data/$CAL $E/data/$IMU $E/data/clip_$K.json $E/data/f_$K.u8 $N 1 1 $N $H/runs/node/$L.csv /tmp/simplerecon-ios-web/mono-hardened/pkg/slam_rs_web_bg.wasm 2> $H/runs/node/$L.log
pixi run --manifest-path $E/py/pixi.toml python -I $H/tools/metrics.py $H/runs/node/$L.csv $GT --label node_$L
