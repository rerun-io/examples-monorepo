#!/usr/bin/env bash
# node.sh <wasm-tag mine|theirs> <label>: node replay of the hardened wasm with the same inputs as jobs_all.txt (hard)
E=/tmp/simplerecon-ios-web/mono-r2/eval; C=/tmp/simplerecon-ios-web/mono-r2/monorepo/packages/slam-rs/configs; W=$1 L=$2
case $W in mine) WASM=/tmp/simplerecon-ios-web/mono-r2/pkg/slam_rs_web_bg.wasm;; theirs) WASM=/tmp/simplerecon-ios-web/mono-hardened/pkg/slam_rs_web_bg.wasm;; esac
read V L2 CLIP FR IMU CAL GT PROF < <(grep "^hard $L " $E/jobs_all.txt)
N=$(python3 -c "import json;print(len(json.load(open('$CLIP'))['frame_t_ns']))")
mkdir -p $E/runs/node_$W
SLAM_IMU_LOOKAHEAD_MS=40 pixi run --manifest-path /tmp/simplerecon-ios-web/E5-slam-rs/pixi.toml node $E/tools/replay_node.mjs $C/msdmg_config.json $C/profiles/$PROF.json $CAL $IMU $CLIP $FR $N 1 1 $N $E/runs/node_$W/$L.csv $WASM 2> $E/runs/node_$W/$L.log
tail -1 $E/runs/node_$W/$L.log
