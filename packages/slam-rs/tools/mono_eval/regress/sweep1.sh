#!/usr/bin/env bash
# sweep1.sh <tag> <bin> <S> <A|B> : one held-out MGO01 sweep run (cuts in sweep/), metrics line
H=/tmp/simplerecon-ios-web/mono-harden; E=/tmp/simplerecon-ios-web/mono-eval-a; C=/tmp/simplerecon-ios-web/mono-final/monorepo/packages/slam-rs/configs
TAG=$1 BIN=$2 S=$3 V=$4; O=$H/runs/sw_$TAG; mkdir -p $O; L=m01${V}_s$S
CAL=$H/data/m01_$V.json; T0=$(python3 -c "import json;print(json.load(open('$H/sweep/m01s$S.json'))['frame_t_ns'][0])")
SLAM_IMU_LOOKAHEAD_MS=40 $BIN $C/msdmg_config.json $C/profiles/mono-phone.json $CAL $H/sweep/m01s${S}_$V.csv $H/sweep/m01s$S.json $H/sweep/m01s$S.u8 600 1 1 600 $O/$L.csv 2> $O/$L.log
pixi run --manifest-path $E/py/pixi.toml python -I $H/tools/metrics.py $O/$L.csv $E/heldout/MGO01/gt.json --label $L --t0-ns $T0
